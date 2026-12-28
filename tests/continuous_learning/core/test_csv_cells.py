import pytest

from continuous_learning.core.csv_cells import from_sheet, to_sheet


@pytest.mark.parametrize("cell", ["=1+1", "+a.jpg", "-1", "@SUM(A1)", "\t=1", "\rx"])
def test_to_sheet_marks_a_cell_that_starts_as_a_formula(cell: str) -> None:
    assert to_sheet(cell) == "'" + cell


@pytest.mark.parametrize("cell", ["", "rose", "a=b", "images/=x.jpg", "'quoted", "1.5"])
def test_to_sheet_leaves_other_cells_as_they_are(cell: str) -> None:
    assert to_sheet(cell) == cell


@pytest.mark.parametrize("cell", ["", "rose", "=1+1", "'=1+1", "''@x", "'quoted", "-", "'", "\tx", "'\r"])
def test_from_sheet_gives_back_what_to_sheet_wrote(cell: str) -> None:
    assert from_sheet(to_sheet(cell)) == cell
