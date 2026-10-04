import ast
from pathlib import Path

import pytest

# ingest/utils.py imports heavy OCR/PDF libraries at module level; load only
# chunk_text so the test runs without them.
_SRC = (Path(__file__).resolve().parents[1] / "ingest" / "utils.py").read_text(encoding="utf-8")
_FN = next(n for n in ast.parse(_SRC).body if isinstance(n, ast.FunctionDef) and n.name == "chunk_text")
_ns: dict = {}
exec(compile(ast.Module(body=[_FN], type_ignores=[]), "utils.py", "exec"), _ns)  # noqa: S102  # carga solo chunk_text del código del repo
chunk_text = _ns["chunk_text"]


def test_chunk_text_overlap_progresses():
    chunks = chunk_text("a" * 250, 100, 20)
    assert [len(c) for c in chunks] == [100, 100, 90]


@pytest.mark.parametrize("size,overlap", [(100, 100), (100, 150), (0, 0), (100, -1)])
def test_chunk_text_rejects_non_advancing_params(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("texto " * 100, size, overlap)
