from tests.continuous_learning.web.page_helpers import read_static


def test_the_import_report_is_one_line_with_the_folder_name_and_the_details_on_demand():
    report = read_static("js", "components", "import-report.js")
    assert "report-compact" in report and "folderName(report.path)" in report and "aria-expanded" in report
    assert "ui.data.report.sum.done" in report and "hidden: !expanded" in report
    css = read_static("css", "data.css")
    assert ".report-more[hidden] { display: none; }" in css
    assert "folderName(state.path)" in read_static("js", "components", "import-card.js")


def test_a_clean_import_report_becomes_a_toast_after_a_while():
    """The import report kept a row above the images until it was hidden (#1358)."""
    script = read_static("js", "components", "import-report.js")
    assert 'if (tone === "ok" || tone === "info") {' in script  # a report that needs a look stays in the page
    assert 'if (!more.hidden || section.matches(":hover, :focus-within")) {' in script
    assert 'toggle.closest(".report")?.classList.remove("report-docked");' in script  # Details brings it back
    css = read_static("css", "data.css")
    docked = css[css.index("@media (min-width: 768px) {\n  .report-docked {") :].split("\n}\n")[0]
    assert (
        "position: fixed;" in docked
        and "#data-report:has(> .report-docked) { margin-block-end: 0; }" in docked
    )
