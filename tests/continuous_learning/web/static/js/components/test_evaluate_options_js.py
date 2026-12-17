from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "evaluate-options.js")

SETUP = """
const setAttribute = Element.prototype.setAttribute;
Element.prototype.setAttribute = function (name, value) {
  setAttribute.call(this, name, value);
  if (name === "checked") this.checked = true;
};
const calls = [];
let respond = () => ({ leave_out_difficult: false });
globalThis.fetch = async (path, init = {}) => {
  calls.push({ path, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : null });
  const out = respond(path, init);
  const status = out?.status ?? 200;
  return { status, ok: status < 400, headers: { get: () => null }, json: async () => out?.body ?? out };
};
const changes = [];
const make = (leaveOut = false, shapes = false) => mod.createEvaluateOptions("/api/projects/p1", leaveOut,
  (on) => changes.push(on), shapes);
const parts = (card) => ({
  input: card.element.querySelector("input"), status: card.element.querySelector(".notice-inline"),
  help: card.element.querySelector("#evaluate-leave-out-help"),
});
"""


@needs_node
def test_the_saved_choice_is_read_as_true_only_when_it_is_exactly_true():
    script = (
        SETUP
        + """
    const answers = [{ leave_out_difficult: true }, { leave_out_difficult: "yes" }, {}];
    const read = [];
    for (const answer of answers) {
      respond = () => answer;
      read.push(await mod.readLeaveOut("/api/projects/p1"));
    }
    return { read, path: calls[0].path };
    """
    )
    assert dom_run(MODULE, script) == {
        "read": [True, False, False],
        "path": "/api/projects/p1/evaluate-options",
    }


@needs_node
def test_the_checkbox_starts_as_the_saved_choice_and_the_help_names_the_kind_of_labels():
    script = (
        SETUP
        + """
    const boxes = parts(make(true, false));
    const shapes = parts(make(false, true));
    return {
      on: boxes.input.checked, off: shapes.input.checked,
      helps: [boxes.help.textContent, shapes.help.textContent], hidden: boxes.status.hidden,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "on": True,
        "off": False,
        "helps": ["ui.evaluate.options.leave_out_help", "ui.evaluate.options.leave_out_help_shapes"],
        "hidden": True,
    }


@needs_node
def test_ticking_the_box_saves_the_choice_and_tells_the_caller_what_the_server_kept():
    script = (
        SETUP
        + """
    respond = (path, init) => ({ leave_out_difficult: JSON.parse(init.body).leave_out_difficult });
    const { input } = parts(make());
    input.checked = true;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await tick();
    await tick();
    return { calls, changes, checked: input.checked, disabled: input.disabled };
    """
    )
    found = dom_run(MODULE, script)
    assert found["calls"] == [
        {
            "path": "/api/projects/p1/evaluate-options",
            "method": "PUT",
            "body": {"leave_out_difficult": True},
        }
    ]
    assert found["changes"] == [True] and found["checked"] is True and found["disabled"] is False


@needs_node
def test_a_refused_save_puts_the_box_back_and_shows_the_error():
    script = (
        SETUP
        + """
    respond = () => ({ status: 500, body: { code: "unknown", params: {}, detail: "Could not save" } });
    const { input, status } = parts(make(false));
    input.checked = true;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await tick();
    await tick();
    return { checked: input.checked, text: status.textContent, hidden: status.hidden, changes,
      disabled: input.disabled };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "checked": False,
        "text": "Could not save",
        "hidden": False,
        "changes": [],
        "disabled": False,
    }


@needs_node
def test_the_error_goes_away_when_the_next_save_starts():
    script = (
        SETUP
        + """
    respond = () => ({ status: 500, body: { code: "unknown", params: {}, detail: "Could not save" } });
    const { input, status } = parts(make(false));
    input.checked = true;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await tick();
    await tick();
    respond = () => ({ leave_out_difficult: true });
    input.checked = true;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await tick();
    await tick();
    return { hidden: status.hidden, changes };
    """
    )
    assert dom_run(MODULE, script) == {"hidden": True, "changes": [True]}
