"""RAG precision matrix.

Four quality metrics per question/answer pair:
  Context Precision   - are the retrieved chunks relevant to the question?
  Answer Faithfulness - is the answer grounded in the retrieved context?
  Answer Relevancy    - does the answer address the question?
  Context Recall      - does the context cover the expected answer?

Metric definitions are unchanged from the original. Only the embedding
backend moved from sentence-transformers to fastembed.
"""
from __future__ import annotations

import numpy as np

from .embeddings import get_embeddings
from .scoring import cosine


def _encode(texts: list[str]) -> list[np.ndarray]:
    return [np.array(v) for v in get_embeddings().embed_documents(texts)]


def context_precision(question: str, contexts: list[str], threshold: float = 0.35) -> float:
    """Fraction of retrieved chunks semantically relevant to the question."""
    if not contexts:
        return 0.0
    q_emb = np.array(get_embeddings().embed_query(question))
    scores = [cosine(q_emb, c) for c in _encode(contexts)]
    return round(sum(1 for s in scores if s >= threshold) / len(contexts), 4)


def answer_faithfulness(answer: str, contexts: list[str]) -> float:
    """Best cosine similarity between the answer and any retrieved chunk."""
    if not contexts or not answer.strip():
        return 0.0
    a_emb = np.array(get_embeddings().embed_query(answer))
    return round(max(cosine(a_emb, c) for c in _encode(contexts)), 4)


def answer_relevancy(question: str, answer: str) -> float:
    """How directly the answer addresses the question."""
    if not answer.strip():
        return 0.0
    q, a = _encode([question, answer])
    return round(cosine(q, a), 4)


def context_recall(expected_answer: str, contexts: list[str]) -> float:
    """How well the retrieved context covers the expected answer."""
    if not contexts or not expected_answer.strip():
        return 0.0
    e_emb = np.array(get_embeddings().embed_query(expected_answer))
    return round(max(cosine(e_emb, c) for c in _encode(contexts)), 4)


def evaluate_row(question: str, answer: str, expected_answer: str,
                 source_docs: list) -> dict:
    contexts = [d.page_content for d in source_docs]
    cp = context_precision(question, contexts)
    af = answer_faithfulness(answer, contexts)
    ar = answer_relevancy(question, answer)
    cr = context_recall(expected_answer, contexts)
    return {
        "question": question,
        "expectedAnswer": expected_answer,
        "generatedAnswer": answer,
        "contextPrecision": cp,
        "answerFaithfulness": af,
        "answerRelevancy": ar,
        "contextRecall": cr,
        "overallScore": round((cp + af + ar + cr) / 4, 4),
    }
