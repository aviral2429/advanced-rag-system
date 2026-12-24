# Document Intelligence API

FastAPI service over the RAG pipeline. Retrieval, scoring and evaluation
logic is unchanged from the original Streamlit app; embeddings moved from
sentence-transformers to fastembed (same model, ONNX instead of PyTorch)
so the service fits in a free-tier container.

## Run locally

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your Groq key in it
uvicorn main:app --reload --port 8000
```

Interactive docs at http://localhost:8000/docs

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness and available models |
| POST | `/api/documents` | Index a PDF, returns a `sessionId` |
| POST | `/api/chat` | Ask a question, returns answer, sources, faithfulness |
| POST | `/api/mcq` | Generate multiple-choice questions |
| POST | `/api/evaluate` | Precision matrix over question/expected-answer pairs |
| DELETE | `/api/documents/{id}` | Drop an indexed document |

Indexes are held in memory, dropped after an hour idle, capped at 40 sessions.

## Environment

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | yes | Free key from console.groq.com |
| `ALLOWED_ORIGINS` | no | Comma-separated CORS origins, defaults to `*` |
| `FAITHFULNESS_THRESHOLD` | no | Below this an answer is flagged, defaults to `0.50` |
