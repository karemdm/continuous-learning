# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.projects.project_models import INSTRUCTIONS_MAX

MODULE = ("components", "project-instructions.js")

SECTION = """
const requests = [];
let status = 200;
globalThis.fetch = async (url, init = {}) => {
  const body = JSON.parse(init.body ?? "{}");
  requests.push([init.method, String(url), body]);
  const data = status === 200 ? { instructions: body.instructions } : { code: "too_long" };
  return { ok: status === 200, status, json: async () => data, headers: new Headers() };
};
const host = document.createElement("section");
host.hidden = true;
const project = { id: "p1", instructions: "old" };
mod.mountProjectInstructions(host, project);
const input = host.querySelector("textarea");
const save = host.querySelector("button");
const said = () => host.querySelector('[role="status"]').textContent;
"""


@needs_node
def test_the_field_stops_at_the_limit_of_the_api():
    shown = dom_run(
        MODULE,
        SECTION + "return [mod.INSTRUCTIONS_MAX, input.getAttribute('maxlength'), input.value, host.hidden];",
    )
    assert shown == [INSTRUCTIONS_MAX, str(INSTRUCTIONS_MAX), "old", False]


@needs_node
def test_the_text_is_sent_to_the_project_and_a_refusal_marks_the_field():
    shown = dom_run(
        MODULE,
        SECTION
        + """
        input.value = "Label the whole object.";
        save.click();
        await tick();
        const kept = [said(), project.instructions, input.getAttribute("aria-invalid")];
        input.value = "";
        save.click();
        await tick();
        const cleared = said();
        status = 422;
        save.click();
        await tick();
        return { requests, kept, cleared, refused: input.getAttribute("aria-invalid"), enabled: !save.disabled };
        """,
    )
    assert shown["requests"][0] == ["PATCH", "/api/projects/p1", {"instructions": "Label the whole object."}]
    assert shown["kept"] == ["ui.project.instructions.saved", "Label the whole object.", None]
    assert shown["cleared"] == "ui.project.instructions.cleared"
    assert shown["refused"] == "true" and shown["enabled"] is True


def test_settings_show_the_section():
    page = read_static("js", "pages", "project.js")
    assert 'mountProjectInstructions(q("#project-instructions"), s.project)' in page
