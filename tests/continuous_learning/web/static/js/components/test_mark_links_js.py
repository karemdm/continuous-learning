from tests.continuous_learning.web.page_helpers import read_static


def test_overview_and_evaluate_link_the_flags_and_checks_to_the_grid():
    links = read_static("js", "components", "mark-links.js")
    assert "requestFilter(projectId, { kind, classIds: [], marks });" in links
    assert 'openMarkedData(project.id, "labeled", { checked: false })' in links
    assert 'openMarkedData(project.id, "all", { flagged: true })' in links
    assert "images?role=reference&flagged=true&limit=1" in links
    summary = read_static("js", "components", "project-summary.js")
    assert "markRows(marks, project, labelsRow)" in summary
    assert "readMarks(project.id, project.type)" in summary
    assert "drawFlaggedReference(flagLine, project);" in read_static("js", "pages", "evaluate.js")
    state = read_static("js", "components", "data", "data-state.js")
    assert 'marks: { ...NO_MARKS, ...(asked?.marks ?? {}), issues: takeFlag("issues", "1") },' in state
    build = read_static("js", "components", "data", "data-build.js")
    assert "...referenceQuery(s), ...markQuery(s.marks), ...idsQuery(s.ids) }," in build
