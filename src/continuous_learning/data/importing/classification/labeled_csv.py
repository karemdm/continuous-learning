"""Reading a labelled dataset from a CSV: one column with the file and one with the class.

The file is UTF-8 with or without a byte order mark (Excel adds one). A file that is not valid UTF-8 is read
as Windows-1252 (what Excel on a Portuguese Windows writes for "CSV (separado por vírgulas)") unless the text
then has control characters, which means it is not text; that is refused with its own message, so a binary
file is never read as names. The delimiter is found from the header (``,``
``;`` or a tab: the one that splits it into the most columns) unless the person names it. The header names
are shown and the person picks the file column and the class column; ``guess_columns`` proposes them from the
usual names in English and Portuguese (``file``, ``path``, ``arquivo``, ``caminho``... and ``class_name``,
``class``, ``label``, ``classe``, ``rótulo``...; case, accents, spaces and hyphens do not matter), so the CSV
that this app exports is read back with no choice to make. When no usual name is found the first two
columns are proposed (``CsvScan.guessed`` is then False, so the interface can say that the choice is worth a
look) and the person picks the right ones.

A path is relative to the folder of the CSV unless it is absolute (a Windows backslash in a relative path is
read as ``/`` elsewhere): a CSV may list images anywhere, as the person chose the CSV, with two exceptions, as
the CSV may have been written by someone else. A row inside the data folder of the app (however its path is
written) and a row on a network share other than the one of the CSV are not read and are reported as not
found: the first would bring back files of the app's own store, and merely looking for the second makes
Windows connect to a computer chosen by whoever wrote the CSV and offer it the person's credentials.
A row whose file is not an image by its extension is left out and counted apart (``Scan.ignored``), as the
import would refuse it; rows whose file does not exist are not imported and are reported by name; rows with
an empty file are skipped; a row with an empty class has no class (it is counted apart and not imported).
Segmentation masks are not looked for in a CSV: every listed file is an image. The ``labels.csv`` of an export
of this app gives an image kept to measure no class and its class in ``reference_class_name``
(``reference_class`` in an older export): such a row takes that class and is listed in ``Scan.measure``, so it
is imported as kept to measure, whatever the labels of the rest are for. Its ``tags`` column (the tags of an
image joined by ``;``) gives the tags the import puts back on the images (``Scan.tags``); ``export_tags``
reads the same column for an export with class folders. In a project with several classes per image a class
cell may hold several names joined by ``;`` (the image gets every one of them) or ``_none`` (``NONE_NAME``:
the image is labelled with none of the classes), as the ``labels.csv`` of such a project is written
(``Scan.sets``).
"""

import csv
import io
import os
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.csv_cells import from_sheet
from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import (
    ColumnMissing,
    CsvNotText,
    FileNotFound,
    FileNotReadable,
    TableNotReadable,
    TooFewColumns,
)
from continuous_learning.core.system_folders import absolute_path, is_inside, network_share, plain_path
from continuous_learning.data.export.plan import REFERENCE_NAME_COLUMNS, TAGS_COLUMN, TAGS_SEPARATOR
from continuous_learning.data.importing.classification.labeled_names import NONE_NAME, normalize_name
from continuous_learning.data.importing.classification.labeled_plan import Scan
from continuous_learning.labeling.classes.label_index import LIST_SEPARATOR
from continuous_learning.projects.image_records import EXTENSIONS, IGNORED_KEPT, Candidate

ENCODING = "utf-8-sig"  # reads UTF-8 with or without the byte order mark
FALLBACK_ENCODING = "cp1252"  # what Excel writes on a Portuguese Windows
CSV_MAX = 1024 * 1024 * 1024  # a CSV larger than this is refused instead of read whole
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")  # control characters other than tab and line ends
DELIMITERS: tuple[str, ...] = (",", ";", "\t")
# Usual names of the column with the file and of the column with the class, as ``column_key`` writes them
FILE_COLUMNS: tuple[str, ...] = (
    "file",
    "path",
    "filename",
    "file_name",
    "filepath",
    "file_path",
    "image",
    "image_path",
    "image_name",
    "img",
    "img_path",
    "name",
    "arquivo",
    "nome_arquivo",
    "nome_do_arquivo",
    "caminho",
    "imagem",
    "nome_imagem",
    "nome_da_imagem",
    "foto",
)
CLASS_COLUMNS: tuple[str, ...] = (
    "class_name",
    "classname",
    "class",
    "label",
    "category",
    "target",
    "class_label",
    "y",
    "classe",
    "nome_classe",
    "nome_da_classe",
    "rotulo",
    "categoria",
    "alvo",
    "etiqueta",
)
SEPARATORS = re.compile(r"[\s\-.]+")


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
        guessed: False when a column was neither named by the person nor found by its usual name (the first
            columns were taken), so the choice deserves a look.
    """

    scan: Scan
    header: Header
    file_column: str
    class_column: str
    rows: int
    guessed: bool = True


def check_csv(path: str) -> Path:
    """Validate the CSV given for an import.

    Args:
        path: the file as typed (``~`` is expanded), a full path.

    Returns:
        The absolute path.

    Raises:
        FolderNotAbsolute: if it is not a full path.
        FileNotFound: if it does not exist or is not a file.
        FileNotReadable: if it cannot be opened.
    """
    file = absolute_path(path)
    if not file.is_file():
        raise FileNotFound(path)
    try:
        with file.open("rb"):
            pass
    except OSError as error:
        raise FileNotReadable(path) from error
    return file.resolve()


def read_text(path: Path) -> io.StringIO:
    """Read a CSV as text: UTF-8 (with or without a BOM), else Windows-1252.

    Args:
        path: the file, as returned by ``check_csv``.

    Returns:
        The text, ready for ``readline`` and ``csv.reader``.

    Raises:
        TableNotReadable: if the file cannot be opened or is larger than ``CSV_MAX``.
        CsvNotText: if the bytes are neither UTF-8 nor Windows-1252 text (a control character shows binary).
    """
    try:
        if path.stat().st_size > CSV_MAX:
            raise TableNotReadable(str(path))
        data = path.read_bytes()
    except OSError as error:
        raise TableNotReadable(str(path)) from error
    try:
        text = data.decode(ENCODING)
    except UnicodeDecodeError:
        try:
            text = data.decode(FALLBACK_ENCODING)
        except UnicodeDecodeError as error:
            raise CsvNotText(str(path)) from error
    if CONTROL.search(text):
        raise CsvNotText(str(path))
    return io.StringIO(text, newline="")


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


def column_key(name: str) -> str:
    """Make a header name comparable: no accents, no case, ``_`` for spaces, hyphens and dots.

    Args:
        name: a column name.

    Returns:
        For example ``Nome do Arquivo`` gives ``nome_do_arquivo`` and ``Rótulo`` gives ``rotulo``.
    """
    plain = "".join(char for char in unicodedata.normalize("NFD", name) if not unicodedata.combining(char))
    return SEPARATORS.sub("_", plain.strip().lower()).strip("_")


def guess_columns(columns: list[str]) -> tuple[str | None, str | None]:
    """Propose the file column and the class column from the usual header names.

    Args:
        columns: the header.

    Returns:
        The names of the file column and of the class column, each None when no usual name is there.
    """
    lowered = {column_key(name): name for name in reversed(columns)}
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


def row_refused(
    folder: str, csv_share: str | None, workspace_root: Path | None, seen: dict[str, bool]
) -> bool:
    """Tell whether the folder of a row may not be read, deciding each folder once.

    Args:
        folder: the folder of the file of the row, plain (``plain_path``).
        csv_share: the network share of the CSV (``network_share``), or None.
        workspace_root: the data folder of the app, or None to leave that check out.
        seen: the answer for each folder decided so far; filled as folders are decided.

    Returns:
        True when the folder is on a network share other than the one of the CSV (it is never reached), or is
        the data folder of the app or inside it.
    """
    refused = seen.get(folder)
    if refused is None:
        share = network_share(folder)
        refused = (share is not None and share != csv_share) or (
            workspace_root is not None and is_inside(folder, workspace_root)
        )
        seen[folder] = refused
    return refused


def file_exists(folder: str, name: str, listings: dict[str, frozenset[str]]) -> bool:
    """Tell whether a file exists, reading each folder once (a large CSV lists many files of few folders).

    Args:
        folder: the folder of the file.
        name: the name of the file.
        listings: the names of the files of each folder read so far, by folder; filled as folders are read.

    Returns:
        True when the folder lists the file, or when the file is there under another case of its name.
    """
    names = listings.get(folder)
    if names is None:
        try:
            with os.scandir(folder) as entries:
                names = frozenset(os.path.normcase(entry.name) for entry in entries if entry.is_file())
        except OSError:
            names = frozenset()
        listings[folder] = names
    return os.path.normcase(name) in names or (bool(names) and os.path.isfile(os.path.join(folder, name)))


def read_header(path: Path, delimiter: str | None = None) -> Header:
    """Read the first line of a CSV.

    Args:
        path: the file, as returned by ``check_csv``.
        delimiter: the delimiter, or None to detect it.

    Returns:
        The delimiter and the column names.

    Raises:
        TableNotReadable: if the file is empty or has no header.
        CsvNotText: if the file is not text.
    """
    line = read_text(path).readline()
    if not line.strip():
        raise TableNotReadable(str(path))
    used = delimiter or detect_delimiter(line)
    columns = next(csv.reader([line], delimiter=used), [])
    return Header(used, [name.strip() for name in columns])


def _fallback(columns: list[str], taken: str | None) -> str | None:
    """Take the first column that is not the one already chosen.

    Args:
        columns: the header.
        taken: the column chosen for the other role, or None.

    Returns:
        The first other column, or None when there is none.
    """
    return next((name for name in columns if name != taken), None)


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
        raise ColumnMissing(column, header.columns)
    return header.columns.index(column)


def scan_csv(
    path: Path,
    file_column: str | None,
    class_column: str | None,
    delimiter: str | None = None,
    several: bool = False,
    workspace_root: Path | None = None,
) -> CsvScan:
    """Read the rows of a CSV: which files to import and the class name of each.

    Args:
        path: the file, as returned by ``check_csv``.
        file_column: the column with the file; None takes the one ``guess_columns`` proposes.
        class_column: the column with the class; None takes the one ``guess_columns`` proposes.
        delimiter: the delimiter, or None to detect it.
        several: True in a project with several classes per image: a class cell may hold several names or
            ``NONE_NAME``.
        workspace_root: the data folder of the app: rows in it are reported as not found (``row_refused``).

    Returns:
        The scan, with the header and the columns used.

    Raises:
        TableNotReadable: if the file is empty or has no header.
        CsvNotText: if the file is not text.
        ColumnMissing: if a column named is not in the header (the error lists the columns it has).
        TooFewColumns: if no usual names are found and the header has fewer than two columns.
    """
    header = read_header(path, delimiter)
    guessed_file, guessed_class = guess_columns(header.columns)
    file_name = file_column if file_column is not None else guessed_file
    class_name = class_column if class_column is not None else guessed_class
    found = file_name is not None and class_name is not None
    if file_name is None:
        file_name = _fallback(header.columns, class_name)
    if class_name is None:
        class_name = _fallback(header.columns, file_name)
    if file_name is None or class_name is None:
        raise TooFewColumns(header.columns)
    file_at, class_at = _position(header, file_name), _position(header, class_name)
    reference_at = _reference_at(header.columns)
    tags_at = header.columns.index(TAGS_COLUMN) if TAGS_COLUMN in header.columns else None
    candidates: list[Candidate] = []
    keys: list[str | None] = []
    measure: set[int] = set()
    tags: dict[int, tuple[str, ...]] = {}
    sets: dict[int, tuple[str, ...]] = {}
    missing: list[str] = []
    ignored: list[str] = []
    listings: dict[str, frozenset[str]] = {}
    refused: dict[str, bool] = {}
    csv_share = network_share(path)
    rows = 0
    try:
        with read_text(path) as handle:
            reader = csv.reader(handle, delimiter=header.delimiter)
            next(reader, None)
            for row in reader:
                if not any(cell.strip() for cell in row):
                    continue
                rows += 1
                cell = _cell(row, file_at)
                if not cell:
                    continue
                target = plain_path(resolve_path(cell, path.parent))
                if target.suffix.lower() not in EXTENSIONS:
                    ignored.append(cell)
                    continue
                folder, base = os.path.split(target)
                if row_refused(folder, csv_share, workspace_root, refused) or not file_exists(
                    folder, base, listings
                ):
                    missing.append(cell)
                    continue
                candidates.append(Candidate(target, base, folder))
                name = _cell(row, class_at)
                if not name and (name := _cell(row, reference_at)):
                    measure.add(len(keys))
                if found_tags := split_tags(_cell(row, tags_at)):
                    tags[len(keys)] = found_tags
                names = split_classes(name) if several else None
                if names is not None:
                    sets[len(keys)] = names
                    name = names[0] if names else ""
                keys.append(name or None)
    except csv.Error as error:
        raise TableNotReadable(str(path)) from error
    scan = Scan(
        candidates, keys, len(ignored), missing, frozenset(measure), tags, sets, tuple(ignored[:IGNORED_KEPT])
    )
    return CsvScan(scan, header, file_name, class_name, rows, found)


def _reference_at(columns: Sequence[str]) -> int | None:
    """Find the column of the name of the class kept to measure that an export of this app writes.

    Args:
        columns: the header.

    Returns:
        Its position, or None when the file has none.
    """
    return next((columns.index(name) for name in REFERENCE_NAME_COLUMNS if name in columns), None)


def _cell(row: list[str], position: int | None) -> str:
    """Read a cell of a row, trimmed and without the mark of text an export put before a formula.

    Args:
        row: the cells of the row.
        position: the column, or None when the CSV does not have it.

    Returns:
        The text (``from_sheet``), or an empty text when the column is missing or the row is shorter.
    """
    return from_sheet(row[position].strip()) if position is not None and position < len(row) else ""


def split_classes(cell: str) -> tuple[str, ...] | None:
    """Read the class cell of a row in a project with several classes per image.

    Args:
        cell: the cell, trimmed.

    Returns:
        The names, trimmed, without empty ones or repeats, in their order, when the cell holds several; an
        empty tuple for ``NONE_NAME`` ("none of these"); None for one name or an empty cell (read as usual).
    """
    if normalize_name(cell) == normalize_name(NONE_NAME):
        return ()
    names = tuple(dict.fromkeys(name.strip() for name in cell.split(LIST_SEPARATOR) if name.strip()))
    return names if len(names) > 1 else None


def split_tags(cell: str) -> tuple[str, ...]:
    """Read the tags of one image from the ``tags`` cell of an export.

    Args:
        cell: the cell (the tags joined by ``;``).

    Returns:
        The tags, trimmed, without empty ones or repeats, in their order.
    """
    return tuple(dict.fromkeys(part.strip() for part in cell.split(TAGS_SEPARATOR) if part.strip()))


def export_tags(path: Path, file_column: str = "file") -> dict[str, tuple[str, ...]]:
    """Read the tags an export of this app wrote in its ``labels.csv``.

    Args:
        path: the ``labels.csv``.
        file_column: the column with the path of the image from the export folder.

    Returns:
        The tags by the path of the file (as written, with ``/``); empty when the file has no tags column or
        cannot be read (the images are then imported without tags).
    """
    try:
        header = read_header(path)
        if TAGS_COLUMN not in header.columns or file_column not in header.columns:
            return {}
        file_at, tags_at = header.columns.index(file_column), header.columns.index(TAGS_COLUMN)
        found: dict[str, tuple[str, ...]] = {}
        with read_text(path) as handle:
            reader = csv.reader(handle, delimiter=header.delimiter)
            next(reader, None)
            for row in reader:
                if (name := _cell(row, file_at)) and (tags := split_tags(_cell(row, tags_at))):
                    found[name.replace("\\", "/")] = tags
    except (AppError, csv.Error, OSError):
        return {}
    return found


def export_sets(
    path: Path, file_column: str = "file", class_column: str = "class_name"
) -> dict[str, tuple[str, ...]]:
    """Read the images an export of this app labelled with several classes or with none of them.

    Args:
        path: the ``labels.csv``.
        file_column: the column with the path of the image from the export folder.
        class_column: the column with the class names (the class kept to measure stands in for an image
            that has none of its own).

    Returns:
        The class names by the path of the file (as written, with ``/``) for an image with several
        classes (in their order) or with none (an empty tuple); an image with one class is not listed
        (its folder says it). Empty when the file cannot be read.
    """
    try:
        header = read_header(path)
        if file_column not in header.columns or class_column not in header.columns:
            return {}
        file_at, class_at = header.columns.index(file_column), header.columns.index(class_column)
        reference_at = _reference_at(header.columns)
        found: dict[str, tuple[str, ...]] = {}
        with read_text(path) as handle:
            reader = csv.reader(handle, delimiter=header.delimiter)
            next(reader, None)
            for row in reader:
                names = split_classes(_cell(row, class_at) or _cell(row, reference_at))
                if (name := _cell(row, file_at)) and names is not None:
                    found[name.replace("\\", "/")] = names
    except (AppError, csv.Error, OSError):
        return {}
    return found
