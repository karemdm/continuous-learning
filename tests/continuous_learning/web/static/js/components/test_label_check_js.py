from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_check_labels_is_one_module_that_every_label_screen_uses():
    # the screen of boxes, polygons and masks walks the labels with the
    # same module
    check = read_static("js", "components", "label-check.js")
    assert "export function buildCheck(s, screen)" in check
    assert (
        "await s.check.screen.settle?.(s, image);" in check
    )  # a change on its way is saved before the check
    assert check.index("settle?.(s, image)") < check.index("await markChecked(s, image, true)")
    assert "openNear(s, removed.index, s.check.screen.showImage)" in check
    assert not (STATIC_DIR / "js" / "components" / "label" / "label-check.js").exists()
    assert "return openNear(s, index, showImage);" in read_static("js", "components", "label", "label-nav.js")
    screen = read_static("js", "components", "boxes", "box-screen.js")
    assert "buildCheck(s, CHECK_SCREEN);" in screen
    assert "settle: (s, image) => s.session.settle(image.id)," in screen
    assert 'help: (s) => s.say("ui.boxes.check.help"),' in screen
    assert "settle: (imageId) =>" in read_static("js", "components", "box-session.js")
    nav = read_static("js", "components", "boxes", "box-nav.js")
    assert "if (isChecking(s)) {\n    showCheckEnd(s);" in nav
    paint = read_static("js", "components", "boxes", "box-paint.js")
    assert "export function paintQueue(s) {\n  paintCheck(s);" in paint
    hooks = read_static("js", "components", "boxes", "box-hooks.js")
    assert 'paintWhich(s);  // "Check labels" keeps walking' in hooks
    build = read_static("js", "components", "boxes", "box-build.js")
    assert "paintWhich(s);\n  paintCheck(s);" in build  # the language change
    # a change to the label takes Checked off at once, before the save (the server drops it with the new rev)
    marks = read_static("js", "components", "boxes", "box-marks.js")
    assert marks.count("uncheck(s, image.id);") == 3 and "if (uncheck(s, imageId) &&" in marks
    assert marks.index("uncheck(s, image.id);\n  s.session.change(") > 0
    # Overview starts the walk and Label opens on it
    links = read_static("js", "components", "mark-links.js")
    asked = '{ segment: null, level: null, includeReference: false, check: "all" }'
    assert f"requestReview(projectId, {asked});" in links
    assert '{ text: t("ui.check.open"), onClick: () => openCheck(project.id) },' in links
    assert "return checkFilter(asked.check, []);" in read_static("js", "components", "review-scope.js")
    card = read_static("js", "components", "labels-card.js")
    # a type of boxes: the row of the Likely boxes waiting, then the rows of the marks
    assert "host.hidden = !review && boxes.length === 0 && marks.length === 0;" in card
    assert "...[links].flat().map(" in card
    assert "export function drawLabels(" not in read_static("js", "components", "project-summary.js")
