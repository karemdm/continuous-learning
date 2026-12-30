import pytest

from continuous_learning.core.errors_data import (
    ColumnMissing,
    CsvNotText,
    FileNotFound,
    FileNotReadable,
    FolderNotAbsolute,
    TableNotReadable,
    TooFewColumns,
)
from continuous_learning.data.importing.classification import labeled_csv
from continuous_learning.data.importing.classification.labeled_csv import (
    check_csv,
    column_key,
    detect_delimiter,
    export_sets,
    export_tags,
    file_exists,
    guess_columns,
    read_header,
    resolve_path,
    row_refused,
    scan_csv,
)


def write_csv(path, text, encoding="utf-8"):
    path.write_bytes(text.encode(encoding))
    return path


@pytest.fixture
def photos(tmp_path, make_image):
    for number in range(3):
        make_image(tmp_path / "pics" / f"{number}.jpg", seed=number)
    return tmp_path


def test_detect_delimiter_picks_the_one_that_splits_the_header_most():
    assert detect_delimiter("file,class,note\n") == ","
    assert detect_delimiter("file;class\n") == ";"
    assert detect_delimiter("file\tclass\n") == "\t"
    assert detect_delimiter('"a;b",c\n') == ","  # quoted text does not count
    assert detect_delimiter("single\n") == ","


def test_guess_columns_uses_the_usual_names_and_prefers_the_class_name():
    assert guess_columns(["image_id", "file", "class_id", "class_name", "source"]) == ("file", "class_name")
    assert guess_columns(["Path", "Label"]) == ("Path", "Label")
    assert guess_columns(["a", "b"]) == (None, None)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (["arquivo", "classe"], ("arquivo", "classe")),
        (["nome_arquivo", "r\u00f3tulo"], ("nome_arquivo", "r\u00f3tulo")),
        (["Nome do Arquivo", "R\u00d3TULO"], ("Nome do Arquivo", "R\u00d3TULO")),
        (["caminho", "rotulo"], ("caminho", "rotulo")),
        (["Imagem", "Categoria"], ("Imagem", "Categoria")),
        (["file-name", "Class Label"], ("file-name", "Class Label")),
        (["img", "y"], ("img", "y")),
        (["filename", "classe"], ("filename", "classe")),
    ],
)
def test_guess_columns_knows_the_usual_names_in_portuguese_and_english(header, expected):
    assert guess_columns(header) == expected


def test_column_key_ignores_case_accents_spaces_hyphens_and_dots():
    assert column_key(" Nome do Arquivo ") == "nome_do_arquivo"
    assert column_key("R\u00f3tulo") == "rotulo" and column_key("file.name") == "file_name"


def test_resolve_path_is_relative_to_the_csv_folder_unless_absolute(tmp_path, monkeypatch):
    assert resolve_path("pics/a.jpg", tmp_path) == tmp_path / "pics" / "a.jpg"
    absolute = (tmp_path / "x.jpg").resolve()
    assert resolve_path(str(absolute), tmp_path / "other") == absolute
    monkeypatch.setattr(labeled_csv.os, "sep", "/")
    assert resolve_path("pics\\a.jpg", tmp_path) == tmp_path / "pics" / "a.jpg"


def test_check_csv_needs_a_readable_file(tmp_path, monkeypatch):
    with pytest.raises(FileNotFound):
        check_csv(str(tmp_path / "nope.csv"))
    with pytest.raises(FileNotFound):
        check_csv(str(tmp_path))
    good = write_csv(tmp_path / "a.csv", "file,class\n")
    assert check_csv(str(good)) == good.resolve()
    monkeypatch.setattr(type(good), "open", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError()))
    with pytest.raises(FileNotReadable):
        check_csv(str(good))


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_a_csv_is_read_with_or_without_bom_and_any_delimiter(photos, encoding, delimiter):
    rows = (
        ["file", "class"],
        ["pics/0.jpg", "Sem defeito"],
        ["pics/1.jpg", "Trinca"],
        ["pics/2.jpg", "Trinca"],
    )
    text = "\n".join(delimiter.join(row) for row in rows) + "\n"
    path = write_csv(photos / "labels.csv", text, encoding)
    found = scan_csv(path, None, None)
    assert found.header.delimiter == delimiter and found.rows == 3
    assert (found.file_column, found.class_column) == ("file", "class")
    assert found.scan.keys == ["Sem defeito", "Trinca", "Trinca"]
    assert [item.name for item in found.scan.candidates] == ["0.jpg", "1.jpg", "2.jpg"]
    assert found.scan.missing == []


def test_the_columns_can_be_chosen_and_quoted_cells_and_crlf_work(photos):
    text = 'id,"my file",kind\r\n1,"pics/0.jpg","a, b"\r\n2,pics/1.jpg,c\r\n'
    path = write_csv(photos / "x.csv", text)
    found = scan_csv(path, "my file", "kind", ",")
    assert found.scan.keys == ["a, b", "c"]


def test_missing_files_and_empty_cells_are_reported_not_imported(photos):
    text = "file,class\npics/0.jpg,A\npics/gone.jpg,A\n,A\npics/1.jpg,\n\n   ,  \n"
    found = scan_csv(write_csv(photos / "x.csv", text), None, None)
    assert found.scan.missing == ["pics/gone.jpg"]
    assert found.scan.keys == ["A", None] and found.rows == 4
    assert [item.name for item in found.scan.candidates] == ["0.jpg", "1.jpg"]


def test_rows_in_the_data_folder_of_the_app_are_reported_not_read(photos, make_image):
    workspace = photos / "ws"
    make_image(workspace / "store" / "00" / "a.jpg", seed=7)
    text = f"file,class\npics/0.jpg,A\nws/store/00/a.jpg,B\n{workspace / 'store' / '00' / 'a.jpg'},C\n"
    found = scan_csv(write_csv(photos / "x.csv", text), None, None, workspace_root=workspace)
    assert [item.name for item in found.scan.candidates] == ["0.jpg"]
    assert found.scan.missing[0] == "ws/store/00/a.jpg" and len(found.scan.missing) == 2


def test_a_row_on_another_network_share_is_never_looked_at(photos, monkeypatch):
    monkeypatch.setattr(
        labeled_csv, "network_share", lambda path: "\\\\evil\\share" if "evil" in str(path) else None
    )
    monkeypatch.setattr(labeled_csv, "file_exists", lambda folder, name, listings: pytest.fail(folder))
    assert row_refused("evil", None, None, {})
    seen: dict[str, bool] = {}
    assert not row_refused("evil", "\\\\evil\\share", None, seen)  # the share of the CSV itself
    assert seen == {"evil": False}
    found = scan_csv(write_csv(photos / "x.csv", "file,class\nevil/a.jpg,A\n"), None, None)
    assert found.scan.missing == ["evil/a.jpg"]


def test_a_row_that_is_not_an_image_is_counted_apart_as_the_import_refuses_it(photos):
    (photos / "pics" / "notes.txt").write_text("x")
    text = "file,class\npics/0.jpg,A\npics/notes.txt,A\npics/nothing.ini,A\n"
    found = scan_csv(write_csv(photos / "x.csv", text), None, None)
    assert [item.name for item in found.scan.candidates] == ["0.jpg"] and found.scan.missing == []
    assert (found.scan.ignored, found.scan.ignored_names) == (2, ("pics/notes.txt", "pics/nothing.ini"))


def test_file_exists_reads_each_folder_once_and_finds_another_case(photos, monkeypatch):
    folder, listings = str(photos / "pics"), {}
    assert file_exists(folder, "0.jpg", listings) and not file_exists(folder, "9.jpg", listings)
    assert not file_exists(str(photos / "nowhere"), "0.jpg", {})
    monkeypatch.setattr(labeled_csv.os, "scandir", None)  # a second read would fail
    assert file_exists(folder, "1.jpg", listings)
    assert file_exists(folder, "0.JPG", listings) == (photos / "pics" / "0.JPG").is_file()


def test_a_short_row_has_no_class(photos):
    found = scan_csv(write_csv(photos / "x.csv", "file,class\npics/0.jpg\n"), None, None)
    assert found.scan.keys == [None]


def test_an_absolute_path_is_used_as_it_is(photos, tmp_path):
    target = (photos / "pics" / "0.jpg").resolve()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    found = scan_csv(write_csv(elsewhere / "x.csv", f"file,class\n{target},A\n"), None, None)
    assert found.scan.candidates[0].path == target


def test_a_column_that_is_not_there_is_an_error(photos):
    path = write_csv(photos / "x.csv", "file,class\n")
    with pytest.raises(ColumnMissing) as caught:
        scan_csv(path, "path", "class")
    assert caught.value.params == {"column": "path", "columns": "file, class"}
    with pytest.raises(ColumnMissing):
        scan_csv(path, "file", "nope")


def test_without_usual_names_the_first_two_columns_are_taken_and_said_so(photos):
    unknown = write_csv(photos / "y.csv", "a,b\npics/0.jpg,X\npics/1.jpg,Y\n")
    found = scan_csv(unknown, None, None)
    assert (found.file_column, found.class_column, found.guessed) == ("a", "b", False)
    assert found.scan.keys == ["X", "Y"]
    half = scan_csv(unknown, None, "a")  # the class is named: the file is the first other column
    assert (half.file_column, half.class_column, half.guessed) == ("b", "a", False)
    named = scan_csv(unknown, "a", "b")
    assert named.guessed is True  # chosen by the person
    usual = scan_csv(write_csv(photos / "z.csv", "file,class\npics/0.jpg,X\n"), None, None)
    assert usual.guessed is True


def test_a_csv_with_one_column_cannot_be_read(photos):
    with pytest.raises(TooFewColumns) as caught:
        scan_csv(write_csv(photos / "one.csv", "pics\npics/0.jpg\n"), None, None)
    assert caught.value.params == {"columns": "pics", "count": 1}


def test_a_csv_larger_than_the_limit_is_not_read(photos, monkeypatch):
    path = write_csv(photos / "big.csv", "file,class\npics/0.jpg,a\n")
    monkeypatch.setattr(labeled_csv, "CSV_MAX", 10)
    with pytest.raises(TableNotReadable):
        read_header(path)


def test_an_empty_file_is_not_a_table(photos):
    with pytest.raises(TableNotReadable):
        read_header(write_csv(photos / "empty.csv", ""))
    with pytest.raises(TableNotReadable):
        read_header(write_csv(photos / "blank.csv", "\n\n"))
    with pytest.raises(TableNotReadable):
        read_header(photos / "missing-file.csv")


def test_an_excel_csv_in_windows_1252_is_read_with_its_accents(photos):
    text = "arquivo;classe\npics/0.jpg;círculo\npics/1.jpg;Irregulár\n"
    scan = scan_csv(write_csv(photos / "excel.csv", text, "cp1252"), None, None)
    assert scan.header.delimiter == ";"
    assert [item.name for item in scan.scan.candidates] == ["0.jpg", "1.jpg"]
    assert scan.scan.keys == ["círculo", "Irregulár"]
    late = write_csv(photos / "late.csv", "file,class\n" + "x,y\n" * 3 + "pics/2.jpg,é\n", "latin-1")
    assert scan_csv(late, None, None).scan.keys == ["é"]


def test_a_file_that_is_not_text_is_refused_with_its_own_error(photos):
    garbage = photos / "garbage.csv"
    garbage.write_bytes(bytes(range(0, 32)) * 4 + b"\x81\x8d")
    with pytest.raises(CsvNotText):
        scan_csv(garbage, None, None)


@pytest.mark.parametrize("column", ["reference_class_id,reference_class_name", "reference_class"])
def test_a_row_an_export_kept_to_measure_takes_its_reference_class_and_is_listed_to_measure(photos, column):
    """The reference columns of an export, or the one column of an older export, give the class to measure."""
    ids = "c001," if "," in column else ""
    text = f"file,class_name,{column}\npics/0.jpg,Crack,\npics/1.jpg,,{ids}Crack\npics/2.jpg,,\n"
    found = scan_csv(write_csv(photos / "labels.csv", text), None, None)
    assert found.scan.keys == ["Crack", "Crack", None]
    assert found.scan.measure == frozenset({1})


def test_the_tags_column_of_an_export_gives_the_tags_of_each_row(photos):
    text = "file,class_name,tags\npics/0.jpg,Crack,night; dusk ;night\npics/1.jpg,Free,\n"
    found = scan_csv(write_csv(photos / "labels.csv", text), None, None)
    assert found.scan.tags == {0: ("night", "dusk")}
    assert export_tags(photos / "labels.csv") == {"pics/0.jpg": ("night", "dusk")}
    assert export_tags(write_csv(photos / "plain.csv", "file,class_name\npics/0.jpg,Crack\n")) == {}
    assert export_tags(photos / "gone.csv") == {}


def test_with_several_classes_a_cell_holds_several_names_or_none_of_these(photos):
    text = "file,class_name\npics/0.jpg,Sky; Tree ;Sky\npics/1.jpg,_None\npics/2.jpg,Tree\n"
    path = write_csv(photos / "labels.csv", text)
    found = scan_csv(path, None, None, several=True)
    assert found.scan.keys == ["Sky", None, "Tree"]
    assert found.scan.sets == {0: ("Sky", "Tree"), 1: ()}
    single = scan_csv(path, None, None)
    assert single.scan.keys == ["Sky; Tree ;Sky", "_None", "Tree"] and single.scan.sets == {}


def test_an_export_lists_the_images_with_several_classes_or_none_and_leaves_the_rest_to_its_folders(photos):
    text = (
        "file,class_name,reference_class_name\npics/0.jpg,Sky;Tree,\npics/1.jpg,_none,\npics/2.jpg,Tree,\n"
        "pics/3.jpg,,Sky;Tree\n"
    )
    path = write_csv(photos / "labels.csv", text)
    assert export_sets(path) == {
        "pics/0.jpg": ("Sky", "Tree"),
        "pics/1.jpg": (),
        "pics/3.jpg": ("Sky", "Tree"),
    }
    assert export_sets(write_csv(photos / "plain.csv", "file\npics/0.jpg\n")) == {}
    assert export_sets(photos / "gone.csv") == {}


def test_a_relative_csv_is_refused():
    with pytest.raises(FolderNotAbsolute):
        labeled_csv.check_csv("labels.csv")


def test_a_cell_an_export_marked_as_text_gives_back_its_name_and_tags(photos):
    text = "file,class_name,tags\npics/0.jpg,'=Crack,'@night;-dusk\npics/1.jpg,'quoted,\n"
    found = scan_csv(write_csv(photos / "labels.csv", text), None, None)
    assert found.scan.keys == ["=Crack", "'quoted"]
    assert found.scan.tags == {0: ("@night", "-dusk")}
