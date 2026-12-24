"""Embeddings backed by fastembed (ONNX).

Same model as before — sentence-transformers/all-MiniLM-L6-v2 — but run
through ONNX Runtime instead of PyTorch. Identical 384-dim vectors, without
the ~800MB torch dependency, which is what lets this fit a free-tier host.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings() -> FastEmbedEmbeddings:
    """Return the shared embedding model, loading it on first use."""
    return FastEmbedEmbeddings(model_name=MODEL_NAME)
