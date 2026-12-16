import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_box_screen, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_the_project_page_picks_the_next_step_from_classes_images_and_labels():
    summary = read_static("js", "components", "project-summary.js")
    assert "pickNextStep" in summary and "ui.next.${step}.action" in summary
    assert 'sectionHref("data", null, null, { import: "folder" })' in summary
    assert 'sectionHref("label")' in summary
    assert "requestTask(" in summary and "drawMetrics" in summary
    assert "ui.type.soon" not in summary  # types that arrive later are not advertised on the page


@needs_node
def test_the_next_step_follows_the_classes_the_images_and_the_labels():
    expression = (
        "[[0, 0, 0], [2, 0, 0], [2, 5, 0], [2, 5, 2], [2, 5, 5]]"
        ".map(([classes, images, labeled]) => pickNextStep({classes, images, labeled}))"
    )
    steps = node_json(("components", "project-summary.js"), "pickNextStep", expression)
    assert steps == ["classes", "images", "label", "keep", "done"]


@needs_node
def test_the_next_step_points_at_the_review_when_only_suggestions_are_left():
    cases = "[[100, 5, 0, 95], [100, 5, 30, 65], [100, 5, 30, 0], [100, 100, 0, 0], [100, 0, 0, 100]]"
    expression = (
        f"{cases}.map(([images, labeled, toLabel, toReview]) =>"
        " pickNextStep({classes: 2, images, labeled, toLabel, toReview}))"
    )
    steps = node_json(("components", "project-summary.js"), "pickNextStep", expression)
    # suggestions wait and every image has one: review; images still to label, or none waiting: as before
    assert steps == ["review", "keep", "keep", "done", "review"]
    summary = read_static("js", "components", "project-summary.js")
    assert 'sectionHref("label", null, null, { segment: "review" })' in summary
    assert "toReview: waiting?.to_review" in summary


@needs_node
def test_the_next_step_points_to_the_versions_once_the_project_has_some():
    cases = "[[0, false], [9, false], [9, true], [0, true], [1, false], [1, true]]"
    expression = (
        f"{cases}.map(([versions, hasCurrent]) => [0, 3].map((references) =>"
        " pickNextStep({classes: 2, images: 100, labeled: 100 - references, references,"
        " versions, hasCurrent})))"
    )
    steps = node_json(("components", "project-summary.js"), "pickNextStep", expression)
    # every image that can be labeled is labeled (the references are not labeled)
    # no versions: as before; versions and none current: choose one; one current: up to date; a single
    # version that is not current: make it current, so there is something to choose among
    expected = [["done", "ready"], ["versions", "versions"], ["current", "current"], ["done", "ready"]]
    assert steps == [*expected, ["version", "version"], ["current", "current"]]
    left = "pickNextStep({classes: 2, images: 100, labeled: 50, versions: 9, hasCurrent: false})"
    assert node_json(("components", "project-summary.js"), "pickNextStep", left) == "keep"
    unmeasured = "{classes: 2, images: 100, labeled: 100, versions: 1, hasCurrent: true, measured: false}"
    unmeasured = f"pickNextStep({unmeasured})"
    assert node_json(("components", "project-summary.js"), "pickNextStep", unmeasured) == "unmeasured"


def test_the_overview_reads_the_versions_and_opens_models_with_the_models_icon():
    summary = read_static("js", "components", "project-summary.js")
    assert "current: info.current" in summary and "versions: versions.models.length" in summary
    assert 'modelsHref(projectId, "versions")' in summary
    assert "firstVersion: versions.models[0]?.number" in summary
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{model}" in texts["ui.next.version.text"] and texts["ui.next.version.title"]
    icons = read_static("js", "shell", "icons.js")
    assert "models:" in icons


@needs_node
def test_hidden_reference_labels_are_not_work_to_do_in_the_next_step():
    cases = (
        "[[2, 100, 10, 90], [2, 100, 4, 90], [2, 100, 0, 90], "
        "[2, 100, 0, 100], [2, 100, 5, 0], [2, 100, 100, 0]]"
    )
    expression = (
        f"{cases}.map(([classes, images, labeled, references]) => "
        "pickNextStep({classes, images, labeled, references}))"
    )
    steps = node_json(("components", "project-summary.js"), "pickNextStep", expression)
    assert steps == ["ready", "keep", "label", "measure", "keep", "done"]
    sums = "[labelableImages(1344, 1284), labelableImages(5), labelableImages(3, 9)]"
    assert node_json(("components", "project-summary.js"), "labelableImages", sums) == [60, 5, 0]


def test_a_segmentation_project_has_its_own_words_in_overview_settings_and_the_info_tab():
    """No classification or detection wording on the segmentation screens."""
    summary = read_static("js", "components", "project-summary.js")
    assert 'SHAPE_TYPES.has(project.type) ? "shapes"' in summary
    assert 't("ui.next.stat.tasks")' not in summary
    panel = read_static("js", "components", "class-panel.js")
    assert '"ui.project.classes.intro_shapes"' in panel and 't("ui.project.classes.counted"' in panel
    assert 'term: s.shaped ? "ui.shapes.info.boxes" : "ui.boxes.info.boxes"' in read_box_screen()
    for lang in ("en", "pt"):
        words = texts(lang)
        for step in ("classes", "label", "ready", "done"):
            assert words[f"ui.next.{step}.text_shapes"] != words[f"ui.next.{step}.text"]
        assert "normal" not in words["ui.project.classes.intro_shapes"].lower()
        assert (
            "{reference}" in words["ui.project.classes.counted"]
            and "{total}" in words["ui.project.classes.counted"]
        )


def test_settings_keeps_the_types_of_the_project_apart_from_the_types_it_can_add():
    script = read_static("js", "components", "project-summary.js")
    assert "ui.project.types.own" in script and "ui.project.types.can_add" in script
    assert "type-offers" in script
    assert 'colspan: "3"' not in script
    for language in ("en", "pt"):
        words = texts(language)
        assert words["ui.project.types.own"] != words["ui.project.types.can_add"]


def test_every_image_labeled_with_no_version_points_to_models():
    """With all examples labeled and nothing to measure, Models is the primary next step."""
    summary = read_static("js", "components", "project-summary.js")
    assert 'done: { href: (projectId) => modelsHref(projectId, "train")' in summary
    for lang in ("en", "pt"):
        words = texts(lang)
        assert words["ui.next.done.title"] == words["ui.next.ready.title"]
        assert words["ui.next.done.action"] == words["ui.learn.button"]
        for suffix in ("", "_boxes", "_shapes"):
            assert "xport" not in words[f"ui.next.done.text{suffix}"]


def test_each_step_has_one_button_named_like_its_action():
    """No step offers the same three area links: one primary button says what happens."""
    summary = read_static("js", "components", "project-summary.js")
    assert 'el("div", { class: "next-step-actions" }, action)' in summary
    steps = ("images", "measure", "label", "keep", "review", "ready", "done", "version", "versions")
    for lang in ("en", "pt"):
        words = texts(lang)
        assert "{review}" in words["ui.next.review.action"] and "{model}" in words["ui.next.version.action"]
        for step in (*steps, "current", "unmeasured"):
            assert words[f"ui.next.{step}.action"]
            assert f"  {step}: {{ href:" in summary


def test_after_a_learning_the_overview_says_how_good_the_newest_version_is():
    """The make-current step shows the main metric with its interval, or that it cannot be measured yet."""
    summary = read_static("js", "components", "project-summary.js")
    assert 'const RESULT_STEPS = new Set(["version", "versions"])' in summary
    assert "newest: newestVersion(versions)" in summary and "primaryOf(card.measure)" in summary
    assert 'el("a", { href: sectionHref("evaluate"), text: t("ui.next.result.evaluate") })' in summary
    for lang in ("en", "pt"):
        words = texts(lang)
        measured = words["ui.next.result.measured"]
        assert all(f"{{{name}}}" in measured for name in ("model", "metric", "value", "low", "high", "n"))
        assert "{model}" in words["ui.next.result.not_enough"] and words["ui.next.result.evaluate"]
