from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "change-type-dialog.js")

SETUP = """
const setAttribute = Element.prototype.setAttribute;
Element.prototype.setAttribute = function (name, value) {
  setAttribute.call(this, name, value);
  if (name === "value") this.value = String(value);
};
const calls = [];
let own = [{ id: "classification", changeable: true }];
let catalogue = [
  { id: "classification", available: true }, { id: "detection", available: true },
  { id: "segmentation", available: false }, { id: "anomaly", available: true },
];
let post = () => ({});
globalThis.fetch = async (path, init = {}) => {
  calls.push({ path, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : null });
  const out = path === "/api/projects/p1/types" ? { types: own }
    : path === "/api/types" ? { types: catalogue } : post();
  const status = out?.status ?? 200;
  return { status, ok: status < 400, headers: { get: () => null }, json: async () => out?.body ?? out };
};
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const changed = [];
const project = { id: "p1", name: "Pets" };
const dialog = () => document.body.querySelector("dialog");
const open = async (current = "classification") => {
  await mod.changeTypeDialog(project, current, (type) => changed.push(type));
  await tick();
};
const targets = () => [...dialog().querySelectorAll('input[name="ct-type"]')];
const submit = () => dialog().querySelector(".dialog-foot .btn-primary");
const choose = (id) => {
  const radio = targets().find((r) => r.value === id);
  radio.checked = true;
  radio.dispatchEvent(new Event("change", { bubbles: true }));
};
const notes = () => [...dialog().querySelectorAll(".ct-notes p")].map((p) => p.textContent);
"""


@needs_node
def test_the_notes_always_warn_about_classes_and_add_one_for_each_end_that_is_the_anomaly_type():
    script = """
    return [
      mod.classNotes("classification", "detection"), mod.classNotes("anomaly", "detection"),
      mod.classNotes("classification", "anomaly"), mod.classNotes("anomaly", "anomaly"),
    ];
    """
    found = dom_run(MODULE, script)
    assert found == [
        ["ui.project.change_type.classes"],
        ["ui.project.change_type.classes", "ui.project.change_type.from_anomaly"],
        ["ui.project.change_type.classes", "ui.project.change_type.to_anomaly"],
        [
            "ui.project.change_type.classes",
            "ui.project.change_type.from_anomaly",
            "ui.project.change_type.to_anomaly",
        ],
    ]


@needs_node
def test_only_available_types_the_project_does_not_have_are_offered_and_nothing_is_chosen_yet():
    script = (
        SETUP
        + """
    await open();
    return {
      offered: targets().map((r) => r.value), submitDisabled: submit().disabled,
      from: dialog().querySelector("p.field strong").textContent,
      selects: dialog().querySelectorAll("select").length,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["offered"] == ["detection", "anomaly"] and found["submitDisabled"] is True
    assert found["selects"] == 0 and found["from"] == "ui.type.classification.chip"


@needs_node
def test_choosing_a_type_enables_the_button_and_shows_the_notes_for_that_change():
    script = (
        SETUP
        + """
    await open();
    choose("anomaly");
    const toAnomaly = { notes: notes(), disabled: submit().disabled };
    choose("detection");
    return { toAnomaly, toBoxes: notes() };
    """
    )
    found = dom_run(MODULE, script)
    assert found["toAnomaly"] == {
        "notes": ["ui.project.change_type.classes", "ui.project.change_type.to_anomaly"],
        "disabled": False,
    }
    assert found["toBoxes"] == ["ui.project.change_type.classes"]


@needs_node
def test_a_project_with_no_type_left_to_change_to_says_so():
    script = (
        SETUP
        + """
    catalogue = [{ id: "classification", available: true }];
    await open();
    return { text: dialog().querySelector("fieldset p.muted").textContent, radios: targets().length,
      disabled: submit().disabled };
    """
    )
    assert dom_run(MODULE, script) == {"text": "ui.project.change_type.none", "radios": 0, "disabled": True}


@needs_node
def test_a_project_with_several_types_asks_which_one_to_change_and_blocks_one_that_is_not_empty():
    script = (
        SETUP
        + """
    own = [{ id: "classification", changeable: true }, { id: "detection", changeable: false }];
    await open("classification");
    const select = dialog().querySelector("#ct-from");
    const options = [...select.querySelectorAll("option")].map((o) => o.value);
    select.value = "detection";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    const blocked = {
      reason: dialog().querySelector("#ct-reason").textContent !== "",
        radios: targets().map((r) => r.disabled),
      submit: submit().disabled, notes: notes(),
    };
    select.value = "classification";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    return { options, blocked, back: { reason: dialog().querySelector("#ct-reason").textContent,
      radios: targets().map((r) => r.disabled) } };
    """
    )
    found = dom_run(MODULE, script)
    assert found["options"] == ["classification", "detection"]
    assert found["blocked"] == {"reason": True, "radios": [True], "submit": True, "notes": []}
    assert found["back"] == {"reason": "", "radios": [False]}


@needs_node
def test_applying_posts_the_change_remembers_the_type_and_reports_it_after_closing():
    script = (
        SETUP
        + """
    await open();
    choose("detection");
    submit().click();
    await tick();
    await tick();
    await new Promise((resolve) => setTimeout(resolve, 10));
    return {
      post: calls.at(-1), changed, gone: dialog() === null, kept: localStorage.getItem("cl.type_p1"),
      toast: region.querySelectorAll(".toast").length,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["post"] == {
        "path": "/api/projects/p1/types/classification/change",
        "method": "POST",
        "body": {"type": "detection"},
    }
    assert found["changed"] == ["detection"] and found["gone"] is True
    assert found["kept"] == "detection" and found["toast"] == 1


@needs_node
def test_a_refused_change_keeps_the_dialog_open_with_the_reason_and_changes_nothing():
    script = (
        SETUP
        + """
    post = () => ({ status: 409, body: { code: "unknown", params: {}, detail: "The type has images" } });
    await open();
    choose("detection");
    submit().click();
    await tick();
    await tick();
    return {
      open: dialog() !== null, reason: dialog().querySelector("#ct-reason").textContent, changed,
      kept: localStorage.getItem("cl.type_p1"),
    };
    """
    )
    assert dom_run(MODULE, script) == {
        "open": True,
        "reason": "The type has images",
        "changed": [],
        "kept": None,
    }


@needs_node
def test_when_the_types_cannot_be_read_an_error_toast_shows_and_no_dialog_opens():
    script = (
        SETUP
        + """
    globalThis.fetch = async () => ({
      status: 500, ok: false, headers: { get: () => null },
      json: async () => ({ code: "unknown", params: {}, detail: "Cannot list types" }),
    });
    await open();
    return { dialog: dialog(),
      toast: region.querySelector(".toast-message").textContent.includes("Cannot list types") };
    """
    )
    assert dom_run(MODULE, script) == {"dialog": None, "toast": True}
