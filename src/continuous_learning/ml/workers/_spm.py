"""A small reader of SentencePiece BPE models, for the text tower of TIPS (no ``sentencepiece`` package).

The ``tokenizer.model`` file of TIPS is a SentencePiece ``ModelProto`` (protocol buffers) of a BPE model with
byte fallback. Only what the encoding needs is read: the pieces with their score and type (field 1) and the
model type (field 2, ``trainer_spec``, field 3). The text is normalised the way the default SentencePiece
normaliser does for plain text (NFKC, spaces collapsed, a leading ``▁``, spaces written as ``▁``); then, as
SentencePiece encodes a BPE model, the characters are merged pair by pair, always the adjacent pair whose
joined piece has the highest score (the leftmost on a tie), until no pair joins into a piece. A symbol that is
not a piece is written as the byte pieces of its UTF-8 bytes (``<0x41>``), or as the unknown id when there is
none. Standard library only.
"""

import struct
import unicodedata
from dataclasses import dataclass
from pathlib import Path

SPACE = "▁"  # the "▁" SentencePiece writes for a space
BPE = 2  # ``TrainerSpec.model_type``
NORMAL, UNKNOWN, USER_DEFINED, BYTE = (
    1,
    2,
    4,
    6,
)  # ``SentencePiece.type``; control and unused pieces never match
WIRE_VARINT, WIRE_64, WIRE_LEN, WIRE_32 = 0, 1, 2, 5


@dataclass(frozen=True)
class Field:
    """One field of a protocol-buffers message.

    Attributes:
        number: the field number.
        wire: the wire type.
        value: an int (varint, fixed) or bytes (length-delimited).
    """

    number: int
    wire: int
    value: int | bytes


def read_varint(data: bytes, at: int) -> tuple[int, int]:
    """Read a varint.

    Args:
        data: the message.
        at: where it starts.

    Returns:
        The value and the position after it.
    """
    value, shift = 0, 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7


def fields(data: bytes) -> list[Field]:
    """Split a message into its fields.

    Args:
        data: the message.

    Returns:
        The fields in file order.

    Raises:
        ValueError: on a wire type this reader does not know (the file is not a SentencePiece model).
    """
    found: list[Field] = []
    at = 0
    while at < len(data):
        key, at = read_varint(data, at)
        number, wire = key >> 3, key & 7
        if wire == WIRE_VARINT:
            value, at = read_varint(data, at)
            found.append(Field(number, wire, value))
        elif wire == WIRE_LEN:
            size, at = read_varint(data, at)
            found.append(Field(number, wire, data[at : at + size]))
            at += size
        elif wire in (WIRE_32, WIRE_64):
            width = 4 if wire == WIRE_32 else 8
            found.append(Field(number, wire, int.from_bytes(data[at : at + width], "little")))
            at += width
        else:
            raise ValueError(f"unknown wire type {wire}")
    return found


def read_piece(data: bytes) -> tuple[str, float, int]:
    """Read one ``SentencePiece`` message.

    Args:
        data: the message.

    Returns:
        The piece, its score and its type.
    """
    piece, score, kind = "", 0.0, NORMAL
    for item in fields(data):
        if item.number == 1 and isinstance(item.value, bytes):
            piece = item.value.decode("utf-8")
        elif item.number == 2 and isinstance(item.value, int):
            score = struct.unpack("<f", item.value.to_bytes(4, "little"))[0]
        elif item.number == 3 and isinstance(item.value, int):
            kind = item.value
    return piece, score, kind


class Bpe:
    """A SentencePiece BPE model read from its file.

    Args:
        path: the ``tokenizer.model`` file.

    Raises:
        ValueError: if the file is not a BPE model.
    """

    def __init__(self, path: Path) -> None:
        self.ids: dict[str, int] = {}
        self.scores: dict[str, float] = {}
        self.bytes: dict[str, int] = {}
        self.unknown = 0
        model_type = 0
        for item in fields(Path(path).read_bytes()):
            if item.number == 1 and isinstance(item.value, bytes):
                self.add(*read_piece(item.value))
            elif item.number == 2 and isinstance(item.value, bytes):
                model_type = next(
                    (int(f.value) for f in fields(item.value) if f.number == 3 and isinstance(f.value, int)),
                    0,
                )
        if model_type != BPE or not self.scores:
            raise ValueError("not a SentencePiece BPE model")

    def add(self, piece: str, score: float, kind: int) -> None:
        """Keep one piece of the file (its id is its position in the file).

        Args:
            piece: the piece.
            score: its score (a higher score merges first).
            kind: its type.
        """
        number = len(self.ids)
        self.ids[piece] = number
        if kind == UNKNOWN:
            self.unknown = number
        elif kind == BYTE:
            self.bytes[piece] = number
        elif kind in (NORMAL, USER_DEFINED):
            self.scores[piece] = score

    @staticmethod
    def normalise(text: str) -> str:
        """Normalise a text the way SentencePiece does before it splits it.

        Args:
            text: the text.

        Returns:
            NFKC, spaces collapsed, a leading ``▁`` and every space written as ``▁``.
        """
        words = unicodedata.normalize("NFKC", text).split()
        return SPACE + SPACE.join(words) if words else ""

    def best_pair(self, symbols: list[str]) -> int | None:
        """Find the adjacent pair to merge next.

        Args:
            symbols: the current symbols.

        Returns:
            The index of the left symbol of the pair whose joined piece scores highest, or None.
        """
        best, where = float("-inf"), None
        for index in range(len(symbols) - 1):
            score = self.scores.get(symbols[index] + symbols[index + 1])
            if score is not None and score > best:
                best, where = score, index
        return where

    def symbol_ids(self, symbol: str) -> list[int]:
        """Give the ids of one merged symbol.

        Args:
            symbol: the symbol.

        Returns:
            Its piece id, else the ids of its byte pieces, else the unknown id.
        """
        if symbol in self.scores:
            return [self.ids[symbol]]
        pieces = [f"<0x{byte:02X}>" for byte in symbol.encode("utf-8")]
        if all(piece in self.bytes for piece in pieces):
            return [self.bytes[piece] for piece in pieces]
        return [self.unknown]

    def encode(self, text: str) -> list[int]:
        """Split a text into piece ids.

        Args:
            text: the text (not normalised yet).

        Returns:
            The ids.
        """
        symbols = list(self.normalise(text))
        where = self.best_pair(symbols)
        while where is not None:
            symbols[where : where + 2] = [symbols[where] + symbols[where + 1]]
            where = self.best_pair(symbols)
        return [number for symbol in symbols for number in self.symbol_ids(symbol)]
