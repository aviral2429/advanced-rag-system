<div align="center">

# Advanced RAG System — Chat, Test & Evaluate Any PDF

**A retrieval-augmented generation (RAG) app that answers questions about your PDFs with cited sources, flags likely hallucinations, generates mock tests, and measures its own retrieval quality.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-1C3C3C?logo=langchain&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-vector%20search-0467DF)
![Groq](https://img.shields.io/badge/Groq-LLaMA%203.3%2070B-F55036)
![Supabase](https://img.shields.io/badge/Supabase-Storage-3ECF8E?logo=supabase&logoColor=white)

</div>

<!-- Tip: add a screenshot or GIF of the Chat tab here, e.g. ![Demo](docs/demo.gif) -->

## Why this project

Most "chat with your PDF" demos stop at retrieval + generation. This one also asks **"how much should I trust that answer?"** Every response is scored for faithfulness to the retrieved context, low-scoring answers are flagged, and a separate evaluation tab measures retrieval quality on your own test questions. The work is connected to my co-authored paper on hybrid RAG for multi-document question answering ([IJRSI, May 2026](https://rsisinternational.org/journals/ijrsi/view/enhanced-retrieval-augmented-generation-framework-for-intelligent-multi-document-question-answering)).

## Features

| | Feature | What it does |
|---|---|---|
| 💬 | **Chat with PDFs** | Grounded answers with source passages and page numbers; the model is instructed to say so when the document doesn't contain the answer |
| 🛡️ | **Hallucination warning** | Each answer gets a faithfulness score; anything below a configurable threshold (default 0.50) is flagged |
| 🧪 | **AI mock tests** | Generates 5–20 multiple-choice questions (Easy / Medium / Hard) from the document, then grades you with explanations |
| 📊 | **Evaluation dashboard** | Logs confidence, faithfulness and latency for every query and charts them over time |
| 🔬 | **Precision matrix** | Run your own Q&A test pairs and get Context Precision, Context Recall, Answer Faithfulness and Answer Relevancy, with radar/bar charts and CSV export |
| ☁️ | **Cloud library** | PDFs are backed up to Supabase Storage so you can re-index them later without re-uploading |
| 🔒 | **Local embeddings** | `all-MiniLM-L6-v2` runs on CPU, so no embedding API key is needed |

## How it works

```mermaid
flowchart LR
    A[PDF upload or URL] --> B[PyPDF loader]
    A -.backup.-> S[(Supabase Storage)]
    B --> C[RecursiveCharacterTextSplitter<br/>1000 chars / 200 overlap]
    C --> D[HuggingFace embeddings<br/>all-MiniLM-L6-v2]
    D --> E[(FAISS index)]
    E -->|top-k chunks| F[LCEL RAG chain<br/>Groq LLM]
    F --> G[Answer + sources]
    G --> H[Faithfulness score<br/>& hallucination flag]
    E --> I[MCQ generator] --> J[Mock test]
    G --> K[Eval log] --> L[Dashboard & precision matrix]
```

**Evaluation metrics.** All four metrics are computed locally with sentence-embedding cosine similarity, so evaluation costs no extra LLM calls:

| Metric | Question it answers | How it's computed |
|---|---|---|
| Context Precision | Were the retrieved chunks relevant? | Share of retrieved chunks whose similarity to the question is ≥ 0.35 |
| Context Recall | Did retrieval cover the expected answer? | Max similarity between the expected answer and any chunk |
| Answer Faithfulness | Is the answer grounded in the context? | Max similarity between the answer and any chunk |
| Answer Relevancy | Does the answer address the question? | Similarity between question and answer |

## Quick start

```bash
git clone https://github.com/aviral2429/advanced-rag-system.git
cd advanced-rag-system
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                 # then fill in your keys
streamlit run app.py
```

Then open <http://localhost:8501>.

### Environment variables

| Variable | Required | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | Yes (or paste it in the sidebar) | [console.groq.com](https://console.groq.com) — free tier available |
| `SUPABASE_URL` | For cloud storage | Supabase → Project Settings → API |
| `SUPABASE_ANON_KEY` | For cloud storage | Supabase → Project Settings → API |
| `SUPABASE_SERVICE_ROLE_KEY` | Optional | Used server-side if present; bypasses RLS, so never expose it client-side |
| `FAITHFULNESS_THRESHOLD` | Optional | Default `0.50` |

The app runs without Supabase; you just won't get the cloud library.

### Supabase setup (optional)

1. Create a Storage bucket named **`pdfs`**.
2. In the SQL editor, run [`setup_supabase_policies.sql`](./setup_supabase_policies.sql).

## Sidebar settings

| Setting | Default | Notes |
|---|---|---|
| LLM model | `llama-3.3-70b-versatile` | Selectable Groq models |
| Chunk size / overlap | 1000 / 200 | Characters |
| Top-K chunks | 4 | Passages retrieved per question |
| Faithfulness threshold | 0.50 | Below this, the answer is flagged |

## Project structure

```
advanced-rag-system/
├── app.py                      # Streamlit UI: Chat, Upload, Mock Test, Evaluation, Precision tabs
├── pdf_loader.py               # Load PDFs from upload or URL
├── text_splitter.py            # Chunking
├── embeddings.py               # Local HuggingFace embeddings
├── vector_store.py             # FAISS index + retriever
├── qa_system.py                # Groq RAG chain (LangChain LCEL)
├── evaluation.py               # Precision-matrix metrics
├── cloud_storage.py            # Supabase Storage upload / list / delete
├── setup_supabase_policies.sql # Storage bucket policies
└── requirements.txt
```

## Tech stack

**Python · Streamlit · LangChain (LCEL) · FAISS · Sentence-Transformers · Groq (LLaMA 3.3 70B) · Supabase Storage · Plotly · Pandas**

## Roadmap

- [ ] Hybrid retrieval (BM25 + dense) with re-ranking
- [ ] Multi-document queries across the whole cloud library
- [ ] LLM-as-judge faithfulness as an option alongside embedding similarity
- [ ] Docker image and one-click deploy

## Author

**Aviral Pandey** — B.Tech CSE (Cloud Computing), SRM IST · AWS Certified AI Practitioner & Cloud Practitioner
[LinkedIn](https://www.linkedin.com/in/aviral-pandey-b9b846177/) · [GitHub](https://github.com/aviral2429)

## License

MIT — see [LICENSE](LICENSE).
