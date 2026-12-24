"""Faithfulness scoring: how well an answer is grounded in its sources."""
from __future__ import annotations

import numpy as np

from .embeddings import get_embeddings


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom == 0 else float(np.dot(a, b) / denom)


def faithfulness(answer: str, source_docs: list) -> float | None:
    """Cosine similarity between the answer and its retrieved context, 0-1.

    Returns None if it cannot be computed, so callers can omit the score
    rather than show an invented one.
    """
    if not answer.strip() or not source_docs:
        return None
    try:
        model = get_embeddings()
        ctx = " ".join(d.page_content for d in source_docs)[:2000]
        score = cosine(
            np.array(model.embed_query(answer)),
            np.array(model.embed_query(ctx)),
        )
        return round(max(0.0, min(1.0, score)), 3)
    except Exception:
        return None
