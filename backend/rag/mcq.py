"""Generate multiple-choice questions from an indexed document."""
from __future__ import annotations

import json
import re

from langchain_groq import ChatGroq

from .qa_system import DEFAULT_MODEL

_PROMPT = """You are an expert educator. Based ONLY on the document context below, \
create exactly {n} multiple-choice questions at {difficulty} difficulty.

Rules:
- Each question must have exactly 4 options labeled A, B, C, D
- Exactly one option is correct
- Include a brief explanation (1-2 sentences) for the correct answer
- Base questions strictly on the provided context
- Return ONLY a valid JSON array, no extra text

Format (return ONLY this JSON, nothing else):
[
  {{
    "question": "Question text here?",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "answer": "A",
    "explanation": "Brief explanation why A is correct."
  }}
]

Document context:
{context}

Generate the JSON now:"""


def generate_mcqs(vectorstore, groq_api_key: str, model_name: str = DEFAULT_MODEL,
                  n_questions: int = 10, difficulty: str = "Medium") -> list[dict]:
    docs = vectorstore.similarity_search("overview summary main topic", k=20)
    context = "\n\n".join(d.page_content for d in docs)[:12000]

    llm = ChatGroq(
        api_key=groq_api_key,
        model_name=model_name,
        temperature=0.4,
        max_tokens=4096,
    )
    raw = llm.invoke(
        _PROMPT.format(n=n_questions, difficulty=difficulty, context=context)
    ).content.strip()

    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        raise ValueError("The model did not return valid JSON for the questions.")

    questions = json.loads(match.group())
    return [
        q for q in questions
        if isinstance(q, dict) and {"question", "options", "answer"} <= q.keys()
    ]
