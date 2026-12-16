import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_chip_versions_reads_the_history_only_when_chosen_or_opened():
    activity = read_static("js", "shell", "activity.js")
    assert 'versions: "ui.activity.filter.versions"' in activity
    assert "if (fresh) {\n      drawVersionHistory(list);" in activity
    assert "drawActivity(false);" in activity  # the refresh of the queue never asks again


def test_the_history_comes_from_its_route_and_names_every_event():
    script = read_static("js", "shell", "activity-versions.js")
    assert "`/api/projects/${project.id}/version-history`" in script
    words = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    for event in ("made", "made_auto", "current", "deleted", "auto_on", "auto_off"):
        assert f'"ui.activity.versions.{event}"' in script
        assert "{model}" in words[f"ui.activity.versions.{event}"] or event.startswith("auto")


def test_a_late_answer_never_replaces_another_chip():
    script = read_static("js", "shell", "activity-versions.js")
    assert 'list.dataset.showing !== "versions"' in script
