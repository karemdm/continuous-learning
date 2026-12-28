"""Text cells of a CSV file that a spreadsheet shows as text, never runs as a formula.

A spreadsheet reads a cell that starts with ``=``, ``+``, ``-`` or ``@`` as a formula (and one that starts
with a tab or a carriage return can hide one of those). A class name, a tag or a file name can come from an
imported dataset, so the exports write such a cell with a leading ``'`` (the mark a spreadsheet reads as
"text") and the CSV import removes it again. A text that already starts with ``'``
before one of those characters gets one more, so reading gives back exactly what was written.
"""

FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")
TEXT_MARK = "'"


def to_sheet(cell: str) -> str:
    """Write a text cell so a spreadsheet shows it as text.

    Args:
        cell: the text.

    Returns:
        The text with one more leading ``'`` when, after its own leading ``'``, it starts as a formula; else
        the text.
    """
    return TEXT_MARK + cell if cell.lstrip(TEXT_MARK).startswith(FORMULA_STARTS) else cell


def from_sheet(cell: str) -> str:
    """Read a text cell written by ``to_sheet``.

    Args:
        cell: the cell.

    Returns:
        The text without the ``'`` that ``to_sheet`` added; any other cell as it is.
    """
    marked = cell.startswith(TEXT_MARK) and cell.lstrip(TEXT_MARK).startswith(FORMULA_STARTS)
    return cell[1:] if marked else cell
