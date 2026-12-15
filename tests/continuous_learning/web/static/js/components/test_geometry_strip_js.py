from tests.continuous_learning.web.page_helpers import read_static


def test_the_geometry_checks_show_a_strip_in_label_a_chip_in_data_and_thresholds_in_settings():
    strip = read_static("js", "components", "geometry-strip.js")
    assert 's.q("#label-work").after(g.element);' in strip  # under the editor
    assert "s.onGeometryFix?.(issue.object_id);" in strip and "/geometry-issues/${kind}" in strip
    assert 'actionLabel: t("ui.label.undo")' in strip  # Ignore this has Undo
    assert "PUT" not in strip and "/boxes" not in strip  # it never writes a label
    screen = read_static("js", "components", "boxes", "box-screen.js")
    assert "buildGeometryStrip(s);" in screen and "buildIssuesFilter(s);" in screen
    assert 'setTool(s, "select");' in screen and "s.editor.select(id);" in screen
    assert "readIssues(s, imageId);" in read_static("js", "components", "boxes", "box-marks.js")
    assert "state=all&geometry_issues=true" in read_static("js", "shell", "image-filter.js")
    assert '"ui.checks.filter"' in read_static("js", "components", "geometry-filter.js")
    flags = read_static("js", "components", "data", "data-flags.js")
    assert "isObjectType(s.project.type)" in flags and '"ui.checks.chip"' in flags
    assert '{ geometry_issues: "true" }' in read_static("js", "components", "image-flags.js")
    report = read_static("js", "components", "labeled-report.js")
    assert (
        'withQueryKey(window.location.hash, "issues", "1")' in report
        and "geometryFigure(labels.geometry)" in report
    )
    settings = read_static("js", "components", "check-settings.js")
    assert "/geometry-checks" in settings and "row.field.hint" in settings
    assert (
        "for: [BOX_TYPES]" in settings and "for: [SHAPE_TYPES]" in settings
    )  # each type shows its own fields
    assert "readCounts(s);" in read_static(
        "js", "components", "data", "data-import.js"
    )  # the chip counts an import
    assert 'mountCheckSettings(q("#project-checks"), project);' in read_static("js", "pages", "project.js")
    assert ".geo-strip {" in read_static("css", "checks.css")
