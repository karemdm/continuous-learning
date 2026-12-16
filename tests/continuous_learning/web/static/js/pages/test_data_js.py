from tests.continuous_learning.web.page_helpers import read_data_page, read_static


def test_every_page_that_shows_a_project_reads_its_types_from_the_type_route():
    for name in ("data.js", "label.js", "project.js"):
        assert "withTypes" in read_static("js", "pages", name), name
    # the list reads every project with its types in one request (``GET /api/project-cards``)
    assert '"/api/project-cards"' in read_static("js", "pages", "projects.js")
    types = read_static("js", "shell", "types.js")
    assert "/api/projects/${projectId}/types`" in types and "/types/${encodeURIComponent(type)}" in types
    assert "project.classes" not in types and ".tasks" not in types
    # the type switcher is in the top bar, for every page of the project (hidden below two types)
    assert "createTypeSwitcher" in read_static("js", "shell", "topbar.js")
    for path in ("components/data-library.js", "pages/project.js"):
        assert "createTypeSwitcher" not in read_static("js", *path.split("/")), path
    assert "createTypeSwitcher" not in read_data_page()
