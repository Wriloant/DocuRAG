"""
Chunking strategy.

Goal: chunks that are semantically self-contained so each embedding represents
one coherent idea, with enough overlap that an answer spanning a boundary is not
lost.

Why sentence-aware rather than a blind fixed-width split: a hard character cut
routinely slices a Bangla word or an English sentence in half, corrupting the
embedding at both ends of the cut. We therefore split on sentence boundaries for
*both* scripts -- the Bangla danda (U+0964) and the Western '.', '?', '!' -- plus
blank lines, then greedily pack sentences up to ``chunk_size`` with a sliding
``chunk_overlap`` carried over from the tail of the previous chunk.
"""
from __future__ import annotations

import re

from .config import settings

# Split after a danda / . / ? / ! / newline, keeping the delimiter with the
# preceding sentence.
_SENT_SPLIT = re.compile(r"(?<=[।\.\?\!])\s+|\n{2,}")


def split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(text.replace("\r", ""))
    return [p.strip() for p in parts if p and p.strip()]


def chunk_text(text: str,
               size: int | None = None,
               overlap: int | None = None) -> list[str]:
    """Greedy sentence packing into ~`size`-char chunks with `overlap`."""
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    sentences = split_sentences(text)
    chunks: list[str] = []
    buf = ""

    for sent in sentences:
        if len(sent) > size:
            # A single very long sentence: flush, then hard-wrap it.
            if buf:
                chunks.append(buf.strip()); buf = ""
            for i in range(0, len(sent), size - overlap):
                chunks.append(sent[i:i + size].strip())
            continue

        if len(buf) + len(sent) + 1 <= size:
            buf = f"{buf} {sent}".strip()
        else:
            chunks.append(buf.strip())
            tail = buf[-overlap:] if overlap else ""      # carry context forward
            buf = f"{tail} {sent}".strip()

    if buf.strip():
        chunks.append(buf.strip())
    return [c for c in chunks if c]
