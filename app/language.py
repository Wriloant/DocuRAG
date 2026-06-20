"""
Lightweight language detection by Unicode script.

For a Bangla/English corpus a full statistical detector (langdetect / fastText)
is overkill and actually less reliable on short, mixed strings. Counting code
points in the Bengali block (U+0980-U+09FF) versus Latin letters is fast,
dependency-free, and deterministic -- which matters because the detected
language is stored as filterable metadata.
"""
import re

_BENGALI = re.compile(r"[\u0980-\u09FF]")
_LATIN = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    """Return 'bn', 'en', or 'mixed'."""
    bn = len(_BENGALI.findall(text))
    en = len(_LATIN.findall(text))
    total = bn + en
    if total == 0:
        return "en"
    bn_ratio = bn / total
    if bn_ratio > 0.85:
        return "bn"
    if bn_ratio < 0.15:
        return "en"
    return "mixed"
