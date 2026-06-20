"""
Local OCR. Nothing leaves the machine -- text is extracted with the open-source
Tesseract engine (Bangla + English traineddata) via pytesseract.

PDF handling has two paths:
  * digital PDF  -> if a page already carries a real text layer, read it directly
                    (instant, lossless, no OCR error).
  * scanned PDF  -> render the page to a high-DPI image with PyMuPDF and OCR it.
This makes the pipeline robust to both born-digital and scanned documents while
keeping OCR cost only where it is actually needed.
"""
from __future__ import annotations

import io
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from .config import settings

pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def ocr_image(image: Image.Image) -> str:
    """Run Tesseract on a PIL image with the configured languages."""
    return pytesseract.image_to_string(image, lang=settings.tesseract_langs)


def _page_to_image(page: "fitz.Page", dpi: int) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def extract_pdf(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for a PDF, OCR-ing scanned pages."""
    out: list[tuple[int, str]] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            digital = page.get_text("text").strip()
            if len(digital) >= settings.pdf_text_min_chars:
                out.append((i, digital))                 # has a real text layer
            else:
                img = _page_to_image(page, settings.ocr_dpi)
                out.append((i, ocr_image(img).strip()))  # scanned -> OCR
    return out


def extract_file(path: str | Path) -> list[tuple[int, str]]:
    """Dispatch by file type. Returns page-indexed text for everything."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext in IMAGE_EXTS:
        return [(1, ocr_image(Image.open(path)).strip())]
    if ext in {".txt", ".md"}:                           # convenience for testing
        return [(1, path.read_text(encoding="utf-8").strip())]
    raise ValueError(f"Unsupported file type: {ext}")
