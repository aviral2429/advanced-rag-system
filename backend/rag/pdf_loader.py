"""Load PDFs into LangChain Documents.

The Streamlit version took an uploaded-file object. The API receives raw
bytes, so that is what this takes.
"""
from __future__ import annotations

import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader


def load_pdf_bytes(data: bytes) -> list:
    """Load a PDF from raw bytes. Returns one Document per page."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        return PyPDFLoader(tmp_path).load()
    finally:
        os.unlink(tmp_path)
