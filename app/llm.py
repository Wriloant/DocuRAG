"""
Answer generation -- fully local.

Default backend is **Ollama** (http://localhost:11434), so generation stays on the
machine with no commercial API. The prompt pins the model to the retrieved
context, tells it to answer in the *same language as the question* (important for
a Bangla/English corpus), and to say it cannot find the answer rather than
hallucinate.

If Ollama is not reachable, the system degrades gracefully to an *extractive*
answer (the most similar chunks, stitched together). The retrieval half of the
RAG system therefore works even with no LLM installed.
"""
from __future__ import annotations

import requests

from .config import settings

_PROMPT = """You are a careful assistant answering questions about a set of \
documents. Use ONLY the context below. If the answer is not in the context, say \
you could not find it in the documents. Answer in the same language as the \
question (Bangla or English).

# Context
{context}

# Question
{question}

# Answer:"""


def _ollama_available() -> bool:
    try:
        requests.get(f"{settings.ollama_url}/api/tags", timeout=2)
        return True
    except Exception:
        return False


def _ollama_generate(prompt: str) -> str:
    r = requests.post(
        f"{settings.ollama_url}/api/generate",
        json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
        timeout=120,
    )
    r.raise_for_status()
    return r.json().get("response", "").strip()


def generate_answer(question: str, contexts: list[dict]) -> dict:
    """Return {answer, backend} given retrieved context chunks."""
    if not contexts:
        return {"answer": "No matching content was found for the given filters.",
                "backend": "none"}

    joined = "\n\n".join(
        f"[{i+1}] ({c['metadata'].get('filename','?')} "
        f"p{c['metadata'].get('page','?')}) {c['text']}"
        for i, c in enumerate(contexts)
    )

    backend = settings.llm_backend
    if backend in ("auto", "ollama") and _ollama_available():
        try:
            ans = _ollama_generate(_PROMPT.format(context=joined, question=question))
            return {"answer": ans, "backend": f"ollama:{settings.ollama_model}"}
        except Exception as e:
            if backend == "ollama":
                raise
            print(f"[llm] ollama failed ({e!s:.80}); using extractive fallback.")

    # Extractive fallback: return the top passages verbatim.
    top = "\n\n".join(f"- {c['text']}" for c in contexts[:3])
    return {"answer": "Most relevant passages (no local LLM running):\n\n" + top,
            "backend": "extractive"}
