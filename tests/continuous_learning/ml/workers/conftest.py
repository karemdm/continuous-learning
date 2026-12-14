"""Workers import their neighbours as top-level modules (``import _common``), because they run as scripts.

A test that imports a worker module as part of the package has no such path, so ``_common``, ``_gfsam`` and
``_spm`` are loaded once here with the workers folder on the path, and stay in ``sys.modules`` for the workers
that ask for them. ``bpe_model`` writes a tiny SentencePiece BPE model (the format of the tokenizer of TIPS).
"""

import struct
import sys
from pathlib import Path

import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = str(Path(RUN_SCRIPT).parent)

sys.path.insert(0, WORKERS)
try:
    import _common  # noqa: F401
    import _gfsam  # noqa: F401
    import _spm  # noqa: F401
finally:
    sys.path.remove(WORKERS)

# (piece, score, type): control 3, unknown 2, normal 1, byte 6; "▁" is the space of SentencePiece
PIECES = [
    ("<pad>", 0.0, 3),
    ("</s>", 0.0, 3),
    ("<unk>", 0.0, 2),
    ("<0xC3>", 0.0, 6),
    ("<0xA9>", 0.0, 6),
    ("\u2581", -1.0, 1),
    ("a", -2.0, 1),
    ("b", -2.0, 1),
    ("c", -2.0, 1),
    ("ab", -3.0, 1),
    ("\u2581a", -4.0, 1),
    ("\u2581ab", -5.0, 1),
    ("bc", -6.0, 1),
]


def varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def field_bytes(number: int, payload: bytes) -> bytes:
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def field_int(number: int, value: int) -> bytes:
    return varint(number << 3) + varint(value)


def piece_message(piece: str, score: float, kind: int) -> bytes:
    score_field = varint(2 << 3 | 5) + struct.pack("<f", score)
    return field_bytes(1, piece.encode("utf-8")) + score_field + field_int(3, kind)


def write_bpe_model(path: Path, model_type: int = 2) -> Path:
    """Write a SentencePiece model with the pieces of ``PIECES`` (``model_type`` 2 is BPE, 1 unigram)."""
    data = b"".join(field_bytes(1, piece_message(*piece)) for piece in PIECES)
    data += field_bytes(2, field_bytes(1, b"tests") + field_int(3, model_type))
    data += field_bytes(3, field_bytes(1, b"nmt_nfkc") + field_int(3, 1))
    path.write_bytes(data)
    return path


@pytest.fixture
def bpe_model(tmp_path):
    return write_bpe_model(tmp_path / "tokenizer.model")


@pytest.fixture
def unigram_model(tmp_path):
    return write_bpe_model(tmp_path / "unigram.model", model_type=1)
