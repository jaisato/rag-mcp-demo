from pathlib import Path

import pytesseract
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from pdf2image import convert_from_path
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError


def extract_text(path: Path, ocr: bool = False) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        try:
            for idx, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                pages.append((idx, text))
        except FileNotDecryptedError as exc:
            # Contraseña de apertura (la de usuario no es la vacía): pypdf no dice qué fichero.
            raise ValueError(f"{path}: PDF protegido con contraseña de apertura; no se puede ingerir") from exc
        if ocr and sum(len(t.strip()) for _, t in pages) < 80:
            pages = []
            for idx, img in enumerate(convert_from_path(str(path)), 1):
                pages.append((idx, pytesseract.image_to_string(img)))
        return pages
    raw = decode_text(path.read_bytes())
    if suffix in {".html", ".htm"}:
        raw = md(str(BeautifulSoup(raw, "html.parser")))
    return [(1, raw)]

def decode_text(raw: bytes) -> str:
    """UTF-8 (con o sin BOM) y, si no lo es, Windows-1252.

    Con `errors="ignore"`, un .txt/.md/.html guardado en Windows-1252/Latin-1 (lo
    habitual en documentación antigua en español) perdía en silencio cada tilde y
    cada eñe ("política" -> "poltica"): el texto indexado ya no casaba con las
    preguntas. El BOM de UTF-8 tampoco debe acabar en el primer fragmento.

    Un UTF-8 con algún byte suelto inválido sigue leyéndose como UTF-8 (solo ese
    byte se sustituye): pasa a Windows-1252 cuando los caracteres no ASCII
    válidos no superan a los inválidos, es decir, cuando no parece UTF-8. Con el
    BOM de UTF-8 al principio no se aplica esa cuenta: la marca declara el fichero
    como UTF-8 y solo se sustituyen los bytes inválidos.
    """
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    as_utf8 = raw.decode("utf-8-sig", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return as_utf8
    invalid = as_utf8.count("\ufffd")
    valid_non_ascii = sum(1 for ch in as_utf8 if ord(ch) > 127) - invalid
    if valid_non_ascii > invalid:
        return as_utf8
    return raw.decode("cp1252", errors="replace")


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
