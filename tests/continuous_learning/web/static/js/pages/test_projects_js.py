import re

from tests.continuous_learning.web.page_helpers import read_static


def test_the_projects_list_is_a_table_with_search_sort_and_a_remembered_view(client):
    page = client.get("/").text
    assert 'id="project-rows"' in page and 'id="projects-search"' in page and 'id="projects-sort"' in page
    assert re.findall(r'data-view="(\w+)"', page) == ["list", "tiles"]
    headers = re.findall(r'<th scope="col"[^>]*data-i18n="ui\.projects\.col\.(\w+)"', page)
    assert headers == ["name", "type", "classes", "images", "labeled", "updated"]
    script = read_static("js", "pages", "projects.js")
    assert 'readSetting("projects_view"' in script and 'writeSetting("projects_view"' in script
    assert all(f"{key}:" in script for key in ("updated", "name", "images"))


def test_a_new_project_opens_after_it_is_created():
    # issue #1155: the dialog closed on the list, so the person had to find and open the new project
    script = read_static("js", "pages", "projects.js")
    create = script[script.index("const create = () =>") : script.index('root.querySelector("#new-project")')]
    assert "openProject(project.id);" in create and "refresh(project.id)" not in create
    assert 'rename: (project) => editProjectDialog(project, "name", (saved) => refresh(saved.id))' in script
