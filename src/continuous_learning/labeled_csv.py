"""Reading a labelled dataset from a CSV: one column with the file and one with the class.

The file is UTF-8 with or without a byte order mark (Excel adds one); anything else is refused with a message
that says to use UTF-8, so a name is never silently garbled. The delimiter is found from the header (``,``
``;`` or a tab: the one that splits it into the most columns) unless the person names it. The header names
are shown and the person picks the file column and the class column; ``guess_columns`` proposes them from the
usual names (``file``, ``path``, ``image``... and ``class_name``, ``class``, ``label``...), so the CSV that
this app exports is read back with no choice to make.

A path is relative to the folder of the CSV unless it is absolute (a Windows backslash in a relative path
is read as ``/`` elsewhere). Rows whose file does not exist are not imported and are reported by name; rows
with an empty file are skipped; a row with an empty class has no class (it is counted apart and not imported).
Segmentation masks are not looked for in a CSV: every listed file is an image.
"""

import csv
import os
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.errors import ColumnMissing, FileNotFound, FileNotReadable, TableNotReadable
from continuous_learning.images import Candidate
from continuous_learning.labeled_import import Scan

ENCODING = "utf-8-sig"  # reads UTF-8 with or without the byte order mark
DELIMITERS: tuple[str, ...] = (",", ";", "\t")
FILE_COLUMNS: tuple[str, ...] = (
    "file",
    "path",
    "filename",
    "file_name",
    "filepath",
    "file_path",
    "image",
    "image_path",
    "img",
    "img_path",
)
CLASS_COLUMNS: tuple[str, ...] = (
    "class_name",
    "classname",
    "class",
    "label",
    "category",
    "target",
    "class_label",
)


@dataclass(frozen=True)
class Header:
    """The first line of a CSV.

    Attributes:
        delimiter: the separator in use.
        columns: the column names, in order (empty names are kept so positions stay right).
    """

    delimiter: str
    columns: list[str]


@dataclass(frozen=True)
class CsvScan:
    """A CSV read with the columns chosen.

    Attributes:
        scan: the files and the class name of each.
        header: the delimiter and the columns.
        file_column: the column used for the file.
        class_column: the column used for the class.
        rows: data rows read (empty lines are not rows).
    """

    scan: Scan
    header: Header
    file_column: str
    class_column: str
    rows: int


def check_csv(path: str) -> Path:
    """Validate the CSV given for an import.

    Args:
        path: the file as typed (``~`` is expanded).

    Returns:
        The absolute path.

    Raises:
        FileNotFound: if it does not exist or is not a file.
        FileNotReadable: if it cannot be opened.
    """
    file = Path(path).expanduser()
    if not file.is_file():
        raise FileNotFound(path)
    try:
        with file.open("rb"):
            pass
    except OSError as error:
        raise FileNotReadable(path) from error
    return file.resolve()


def detect_delimiter(line: str) -> str:
    """Find the delimiter of a header line: the one that splits it into the most columns.

    Args:
        line: the first line of the file.

    Returns:
        ``,``, ``;`` or a tab (the first of them on a tie, and ``,`` when none splits the line).
    """
    best, count = ",", 1
    for delimiter in DELIMITERS:
        found = len(next(csv.reader([line], delimiter=delimiter), []))
        if found > count:
            best, count = delimiter, found
    return best


def guess_columns(columns: list[str]) -> tuple[str | None, str | None]:
    """Propose the file column and the class column from the usual header names.

    Args:
        columns: the header.

    Returns:
        The names of the file column and of the class column, each None when no usual name is there.
    """
    lowered = {name.strip().lower(): name for name in reversed(columns)}
    file = next((lowered[name] for name in FILE_COLUMNS if name in lowered), None)
    chosen = next((lowered[name] for name in CLASS_COLUMNS if name in lowered), None)
    return file, chosen


def resolve_path(cell: str, folder: Path) -> Path:
    r"""Turn the path of a row into a file path.

    Args:
        cell: the text of the cell, trimmed.
        folder: the folder of the CSV.

    Returns:
        The path as it is when it is absolute, else relative to ``folder`` (with ``\`` read as ``/`` on a
        system whose separator is ``/``).
    """
    path = Path(cell)
    if path.is_absolute():
        return path
    return folder / (cell.replace("\\", "/") if os.sep == "/" else cell)


def read_header(path: Path, delimiter: str | None = None) -> Header:
    """Read the first line of a CSV.

    Args:
        path: the file, as returned by ``check_csv``.
        delimiter: the delimiter, or None to detect it.

    Returns:
        The delimiter and the column names.

    Raises:
        TableNotReadable: if the file is empty, has no header or is not UTF-8 text.
    """
    try:
        with path.open(encoding=ENCODING, newline="") as handle:
            line = handle.readline()
    except (UnicodeDecodeError, OSError) as error:
        raise TableNotReadable(str(path)) from error
    if not line.strip():
        raise TableNotReadable(str(path))
    used = delimiter or detect_delimiter(line)
    columns = next(csv.reader([line], delimiter=used), [])
    return Header(used, [name.strip() for name in columns])


def _position(header: Header, column: str) -> int:
    """Find the position of a column.

    Args:
        header: the header.
        column: the name asked for.

    Returns:
        The position of the first column with that name.

    Raises:
        ColumnMissing: if there is none.
    """
    if column not in header.columns:
        raise ColumnMissing(column)
    return header.columns.index(column)


def scan_csv(
    path: Path, file_column: str | None, class_column: str | None, delimiter: str | None = None
) -> CsvScan:
    """Read the rows of a CSV: which files to import and the class name of each.

    Args:
        path: the file, as returned by ``check_csv``.
        file_column: the column with the file; None takes the one ``guess_columns`` proposes.
        class_column: the column with the class; None takes the one ``guess_columns`` proposes.
        delimiter: the delimiter, or None to detect it.

    Returns:
        The scan, with the header and the columns used.

    Raises:
        TableNotReadable: if the file is empty, has no header or is not UTF-8 text.
        ColumnMissing: if a column is not in the header (or, with no name given, none could be guessed; the
            name in the error is then ``file`` or ``class``).
    """
    header = read_header(path, delimiter)
    guessed_file, guessed_class = guess_columns(header.columns)
    file_name = file_column if file_column is not None else guessed_file
    class_name = class_column if class_column is not None else guessed_class
    if file_name is None:
        raise ColumnMissing("file")
    if class_name is None:
        raise ColumnMissing("class")
    file_at, class_at = _position(header, file_name), _position(header, class_name)
    candidates: list[Candidate] = []
    keys: list[str | None] = []
    missing: list[str] = []
    rows = 0
    try:
        with path.open(encoding=ENCODING, newline="") as handle:
            reader = csv.reader(handle, delimiter=header.delimiter)
            next(reader, None)
            for row in reader:
                if not any(cell.strip() for cell in row):
                    continue
                rows += 1
                cell = row[file_at].strip() if file_at < len(row) else ""
                if not cell:
                    continue
                target = resolve_path(cell, path.parent)
                if not target.is_file():
                    missing.append(cell)
                    continue
                candidates.append(Candidate(target, target.name, str(target.parent)))
                name = row[class_at].strip() if class_at < len(row) else ""
                keys.append(name or None)
    except (UnicodeDecodeError, OSError, csv.Error) as error:
        raise TableNotReadable(str(path)) from error
    return CsvScan(Scan(candidates, keys, 0, missing), header, file_name, class_name, rows)
