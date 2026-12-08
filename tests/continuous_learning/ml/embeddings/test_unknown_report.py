from continuous_learning.ml.embeddings import unknown_report as report


def test_ignored_images_are_kept_added_and_taken_back(tmp_path):
    assert report.ignored_ids(tmp_path) == set()
    report.ignore(tmp_path, {"b", "a"})
    report.ignore(tmp_path, {"c"})
    assert report.ignored_ids(tmp_path) == {"a", "b", "c"}
    report.unignore(tmp_path, {"b", "zzz"})
    assert report.ignored_ids(tmp_path) == {"a", "c"}


def test_a_damaged_ignore_file_hides_nothing(tmp_path):
    (tmp_path / report.IGNORED_FILE).write_text("{not json", encoding="utf-8")
    assert report.ignored_ids(tmp_path) == set()


def test_a_batch_is_named_by_its_folder_never_by_the_path():
    assert report.folder_name("C:/Users/someone/Pictures/spring batch/") == "spring batch"
    assert report.folder_name(chr(92).join(["C:", "Users", "someone", "frost", ""])) == "frost"
    assert report.folder_name("/home/someone/data/frost") == "frost"
    assert report.folder_name("upload") == "upload"
    assert report.folder_name("") == ""
