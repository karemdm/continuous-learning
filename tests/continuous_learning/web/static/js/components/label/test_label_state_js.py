from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-state.js")


@needs_node
def test_create_state_keeps_what_mount_received():
    shown = dom_run(
        MODULE,
        """
const root = document.createElement("div");
const project = { id: "p1", type: "detection" };
const signal = { aborted: false };
const scope = { task: 2, job: 5 };
const s = mod.createState(root, project, signal, scope);
return {
  keys: Object.keys(s).sort(),
  root: s.root === root, project: s.project === project,
  signal: s.signal === signal, scope: s.scope === scope,
};
""",
    )

    assert shown["keys"] == ["project", "root", "scope", "signal"]
    assert shown["root"] and shown["project"] and shown["signal"] and shown["scope"]


@needs_node
def test_a_state_without_scope_keeps_null_and_each_state_is_its_own_object():
    shown = dom_run(
        MODULE,
        """
const root = document.createElement("div");
const a = mod.createState(root, { id: "a" }, { aborted: false }, null);
const b = mod.createState(root, { id: "b" }, { aborted: false }, null);
a.extra = 1;
return { scope: a.scope, split: a !== b, leaked: "extra" in b };
""",
    )

    assert shown == {"scope": None, "split": True, "leaked": False}


@needs_node
def test_q_finds_an_element_of_the_screen_by_selector():
    shown = dom_run(
        MODULE,
        """
const root = document.createElement("div");
const save = document.createElement("button");
save.setAttribute("id", "label-save");
const inner = document.createElement("span");
inner.classList.add("name");
save.append(inner);
root.append(save);
const s = mod.createState(root, {}, { aborted: false }, null);
return {
  byId: mod.q(s, "#label-save") === save,
  byClass: mod.q(s, ".name") === inner,
  nested: mod.q(s, "#label-save .name") === inner,
};
""",
    )

    assert shown == {"byId": True, "byClass": True, "nested": True}


@needs_node
def test_q_gives_null_for_an_element_that_is_not_there_and_ignores_the_outside():
    shown = dom_run(
        MODULE,
        """
const outside = document.createElement("div");
outside.setAttribute("id", "elsewhere");
document.body.append(outside);
const root = document.createElement("div");
const s = mod.createState(root, {}, { aborted: false }, null);
return { missing: mod.q(s, "#label-save"), outside: mod.q(s, "#elsewhere") };
""",
    )

    assert shown == {"missing": None, "outside": None}
