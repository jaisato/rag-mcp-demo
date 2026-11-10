import ast
from pathlib import Path

import pytest

# ingest/utils.py imports heavy OCR/PDF libraries at module level; load only
# chunk_text so the test runs without them.
_SRC = (Path(__file__).resolve().parents[1] / "ingest" / "utils.py").read_text(encoding="utf-8")
_FNS = [
    n for n in ast.parse(_SRC).body
    if isinstance(n, ast.FunctionDef) and n.name in {"chunk_text", "decode_text"}
]
_ns: dict = {}
exec(compile(ast.Module(body=_FNS, type_ignores=[]), "utils.py", "exec"), _ns)  # noqa: S102  # carga solo chunk_text y decode_text del código del repo
chunk_text = _ns["chunk_text"]
decode_text = _ns["decode_text"]


def test_chunk_text_overlap_progresses():
    chunks = chunk_text("a" * 250, 100, 20)
    assert [len(c) for c in chunks] == [100, 100, 90]


@pytest.mark.parametrize("size,overlap", [(100, 100), (100, 150), (0, 0), (100, -1)])
def test_chunk_text_rejects_non_advancing_params(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("texto " * 100, size, overlap)


def test_decode_text_keeps_accents_from_windows_1252_files():
    texto = "Política de vacaciones: el año empieza en enero (€)."
    # Antes, errors="ignore" daba "Poltica de vacaciones: el ao empieza..."
    assert decode_text(texto.encode("cp1252")) == texto
    assert decode_text(texto.encode("utf-8")) == texto
    assert decode_text(b"\xef\xbb\xbf" + texto.encode("utf-8")) == texto
    # Un UTF-8 con un byte suelto inválido no se reinterpreta entero como cp1252.
    roto = texto.encode("utf-8") + b" \xff fin"
    assert decode_text(roto) == texto + " \ufffd fin"


def test_decode_text_trusts_the_utf8_bom_despite_an_invalid_byte():
    texto = "El año empieza en enero."
    # Con tantos bytes inválidos como caracteres no ASCII válidos caía a cp1252 pese
    # al BOM: "ï»¿El aÃ±o empieza en enero.ÿ" (mojibake y el BOM a la vista).
    assert decode_text(b"\xef\xbb\xbf" + texto.encode("utf-8") + b"\xff") == texto + "\ufffd"
