from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.ml.versions.history import NOTE_MAX


def test_the_field_stops_at_the_limit_of_the_api():
    script = read_static("js", "components", "version-note.js")
    assert f"NOTE_MAX = {NOTE_MAX};" in script
    assert "field.input.maxLength = NOTE_MAX" in script


def test_the_note_is_sent_to_its_version():
    script = read_static("js", "components", "version-note.js")
    assert "`${base}/models/${number}/note`" in script and 'method: "PUT"' in script


def test_the_card_and_the_table_show_the_note():
    versions = read_static("js", "components", "version-list.js")
    assert 'drawn.querySelector(".run-head").after(noteLine(' in versions
    assert "version-row-note" in versions
