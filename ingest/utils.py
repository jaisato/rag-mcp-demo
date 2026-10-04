from pathlib import Path

import pytesseract
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from pdf2image import convert_from_path
from pypdf import PdfReader


def extract_text(path: Path, ocr: bool = False) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            pages.append((idx, text))
        if ocr and sum(len(t.strip()) for _, t in pages) < 80:
            pages = []
            for idx, img in enumerate(convert_from_path(str(path)), 1):
                pages.append((idx, pytesseract.image_to_string(img)))
        return pages
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if suffix in {".html", ".htm"}:
        raw = md(str(BeautifulSoup(raw, "html.parser")))
    return [(1, raw)]

def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    # overlap >= size made `start` never advance: infinite loop that kept
    # appending the same chunk until the process ran out of memory.
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("chunk size must be > 0 and 0 <= overlap < size")
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks
