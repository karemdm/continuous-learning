from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.projects.project_models import INSTRUCTIONS_MAX


def test_the_field_stops_at_the_limit_of_the_api():
    script = read_static("js", "components", "project-instructions.js")
    assert f"INSTRUCTIONS_MAX = {INSTRUCTIONS_MAX};" in script
    assert "maxlength: String(INSTRUCTIONS_MAX)" in script


def test_the_text_is_sent_to_the_project():
    script = read_static("js", "components", "project-instructions.js")
    assert "`/api/projects/${s.project.id}`" in script
    assert "body: { instructions: s.input.value }" in script


def test_settings_show_the_section():
    page = read_static("js", "pages", "project.js")
    assert 'mountProjectInstructions(q("#project-instructions"), project)' in page
