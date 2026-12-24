"""Document Intelligence API.

A thin HTTP layer over the RAG modules in `rag/`. All retrieval, scoring and
evaluation logic is unchanged from the original Streamlit app; this file only
handles requests, sessions and errors.
"""
from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag import evaluation
from rag.mcq import generate_mcqs
from rag.pdf_loader import load_pdf_bytes
from rag.qa_system import DEFAULT_MODEL, ask_question, build_qa_chain
from rag.scoring import faithfulness
from rag.store import Session, store
from rag.text_splitter import split_documents
from rag.vector_store import create_vector_store, get_retriever
from rag.embeddings import get_embeddings

load_dotenv()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
THRESHOLD = float(os.getenv("FAITHFULNESS_THRESHOLD", "0.50"))

app = FastAPI(title="Document Intelligence API", version="1.0.0")

_origins = os.getenv("ALLOWED_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _origins.strip() == "*"
    else [o.strip() for o in _origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


def groq_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "The server has no Groq API key configured.")
    return key


def get_session(session_id: str):
    session = store.get(session_id)
    if session is None:
        raise HTTPException(404, "That document is no longer indexed. Upload it again.")
    return session


def _sources(docs: list) -> list[dict]:
    return [
        {
            "page": (d.metadata or {}).get("page"),
            "source": (d.metadata or {}).get("source"),
            "excerpt": d.page_content[:600],
        }
        for d in docs
    ]


# ── Schemas ──────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    sessionId: str
    question: str = Field(min_length=1, max_length=2000)
    model: str = DEFAULT_MODEL


class McqRequest(BaseModel):
    sessionId: str
    count: int = Field(default=5, ge=1, le=20)
    difficulty: str = "Medium"
    model: str = DEFAULT_MODEL


class EvalPair(BaseModel):
    question: str
    expectedAnswer: str


class EvalRequest(BaseModel):
    sessionId: str
    pairs: list[EvalPair] = Field(min_length=1, max_length=10)
    model: str = DEFAULT_MODEL


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status": "ok", "models": MODELS, "faithfulnessThreshold": THRESHOLD}


@app.post("/api/documents")
async def index_document(
    file: UploadFile = File(...),
    chunkSize: int = Form(1000),
    chunkOverlap: int = Form(200),
    topK: int = Form(4),
    model: str = Form(DEFAULT_MODEL),
    key: str = Depends(groq_key),
):
    """Index a PDF and return a session id used by every other endpoint."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files can be indexed.")

    data = await file.read()
    if not data:
        raise HTTPException(400, "That file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            413, f"That file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)}MB."
        )

    started = time.perf_counter()
    try:
        pages = load_pdf_bytes(data)
    except Exception:
        raise HTTPException(422, "That PDF could not be read. It may be corrupted.")

    # PyPDFLoader records the server-side temp path; replace it with the
    # name the user actually uploaded so no internal path reaches the client.
    for page in pages:
        page.metadata = {**(page.metadata or {}), "source": file.filename}

    if not any(p.page_content.strip() for p in pages):
        raise HTTPException(
            422,
            "No text found in that PDF. Scanned documents need OCR before indexing.",
        )

    chunks = split_documents(
        pages,
        chunk_size=max(200, min(chunkSize, 4000)),
        chunk_overlap=max(0, min(chunkOverlap, 1000)),
    )
    vectorstore = create_vector_store(chunks, get_embeddings())
    retriever = get_retriever(vectorstore, k=max(1, min(topK, 12)))

    session_id = store.put(Session(
        vectorstore=vectorstore,
        qa_bundle=build_qa_chain(retriever, key, model_name=model),
        filename=file.filename,
        pages=len(pages),
        chunks=len(chunks),
        top_k=topK,
        model=model,
    ))
    return {
        "sessionId": session_id,
        "filename": file.filename,
        "pages": len(pages),
        "chunks": len(chunks),
        "elapsedMs": round((time.perf_counter() - started) * 1000),
    }


@app.post("/api/chat")
def chat(req: ChatRequest, key: str = Depends(groq_key)):
    session = get_session(req.sessionId)

    if req.model != session.model:
        session.qa_bundle = build_qa_chain(
            get_retriever(session.vectorstore, k=session.top_k),
            key,
            model_name=req.model,
        )
        session.model = req.model

    started = time.perf_counter()
    try:
        answer, docs = ask_question(session.qa_bundle, req.question)
    except Exception as exc:
        raise HTTPException(502, f"The language model could not be reached: {exc}")

    score = faithfulness(answer, docs)
    return {
        "answer": answer,
        "sources": _sources(docs),
        "faithfulness": score,
        "unreliable": score is not None and score < THRESHOLD,
        "latencyMs": round((time.perf_counter() - started) * 1000),
        "model": req.model,
    }


@app.post("/api/mcq")
def mcq(req: McqRequest, key: str = Depends(groq_key)):
    session = get_session(req.sessionId)
    try:
        questions = generate_mcqs(
            session.vectorstore, key,
            model_name=req.model,
            n_questions=req.count,
            difficulty=req.difficulty,
        )
    except ValueError as exc:
        raise HTTPException(502, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"The questions could not be generated: {exc}")

    if not questions:
        raise HTTPException(502, "No usable questions came back. Try again.")
    return {"questions": questions}


@app.post("/api/evaluate")
def evaluate(req: EvalRequest, key: str = Depends(groq_key)):
    session = get_session(req.sessionId)
    rows = []
    for pair in req.pairs:
        try:
            answer, docs = ask_question(session.qa_bundle, pair.question)
        except Exception as exc:
            raise HTTPException(502, f"The language model could not be reached: {exc}")
        rows.append(evaluation.evaluate_row(
            pair.question, answer, pair.expectedAnswer, docs
        ))
    return {"rows": rows}


@app.delete("/api/documents/{session_id}")
def drop_document(session_id: str):
    return {"removed": store.drop(session_id)}
