"""La ingesta lee los PDF con permisos restringidos (cifrados con AES y contraseña de usuario vacía)."""

import io
import re
import sys
from pathlib import Path

import pytest

INGEST = Path(__file__).resolve().parents[1] / "ingest"
sys.path.insert(0, str(INGEST))


def _pdf_con_texto(texto: str) -> bytes:
    """PDF mínimo de una página con `texto` (fuente Helvetica) y tabla xref válida."""
    stream = f"BT /F1 12 Tf 72 720 Td ({texto}) Tj ET".encode()
    objetos = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for n, obj in enumerate(objetos, start=1):
        offsets.append(len(pdf))
        pdf += f"{n} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objetos) + 1}\n0000000000 65535 f \n".encode()
    pdf += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    pdf += f"trailer\n<< /Size {len(objetos) + 1} /Root 1 0 R >>\n".encode()
    pdf += f"startxref\n{xref}\n%%EOF\n".encode()
    return pdf


@pytest.mark.parametrize("algoritmo", ["AES-128", "AES-256"])
def test_extract_text_lee_pdf_restringido_con_aes(tmp_path, algoritmo):
    # Solo restringe imprimir o copiar: es lo habitual en documentación corporativa.
    utils = pytest.importorskip("utils")  # pytesseract, pdf2image, bs4... de ingest/requirements.txt
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(_pdf_con_texto("Las guardias se pagan aparte"))))
    writer.encrypt(user_password="", owner_password="propietario", algorithm=algoritmo)
    path = tmp_path / "restringido.pdf"
    writer.write(path)

    pages = utils.extract_text(path)

    assert [page for page, _ in pages] == [1]
    assert "Las guardias se pagan aparte" in pages[0][1]


@pytest.mark.parametrize("algoritmo", ["RC4-128", "AES-256"])
def test_extract_text_rechaza_pdf_con_contrasena_de_apertura_nombrando_el_fichero(tmp_path, algoritmo):
    # Antes: pypdf.errors.FileNotDecryptedError("File has not been decrypted"), sin decir qué
    # fichero de los de `make ingest` era el que no se podía abrir.
    utils = pytest.importorskip("utils")
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(_pdf_con_texto("Las guardias se pagan aparte"))))
    writer.encrypt(user_password="secreto", owner_password="propietario", algorithm=algoritmo)
    path = tmp_path / "nominas.pdf"
    writer.write(path)

    with pytest.raises(ValueError, match=r"nominas\.pdf.*contraseña"):
        utils.extract_text(path)


def test_la_imagen_de_ingesta_instala_cryptography():
    """Sin cryptography pypdf lanza DependencyError con los PDF AES y `make ingest` aborta.

    El CI instala juntos app/ e ingest/requirements.txt, y en la API cryptography llega
    por mcp (pyjwt[crypto]): el test anterior pasaría aunque la imagen de ingesta, que
    solo instala ingest/requirements.txt, no pudiera leer esos PDF.
    """
    requirements = (INGEST / "requirements.txt").read_text(encoding="utf-8")
    assert re.search(r"^pypdf\[crypto\]==", requirements, re.MULTILINE)
