from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "training-set-form.js")

SETUP = """
const calls = [];
const routes = {};
globalThis.fetch = async (path, init = {}) => {
  const method = init.method ?? "GET";
  calls.push({ method, path, body: init.body ? JSON.parse(init.body) : null });
  const hit = routes[`${method} ${path}`];
  const out = typeof hit === "function" ? hit() : hit;
  return {
    status: out?.status ?? 200,
    ok: (out?.status ?? 200) < 400,
    headers: { get: () => null },
    json: async () => out?.data ?? out ?? {},
  };
};
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastTexts = () => toasts.children.map((toast) => toast.textContent);
const settle = async () => { for (let i = 0; i < 6; i += 1) { await tick(); } };
const dialogOf = () => document.body.querySelector("dialog");
const press = (selector) => dialogOf().querySelector(selector).click();
const pressed = (choice) => choice.element.querySelectorAll("button")
  .map((b) => [b.getAttribute("data-value"), b.getAttribute("aria-pressed")]);
"""


@needs_node
def test_the_request_carries_the_format_for_boxes_the_masks_output_for_shapes_and_nothing_for_classes():
    code = (
        SETUP
        + """
        return [
          mod.formatBody("detection", { format: "yolo", output: null }),
          mod.formatBody("segmentation", { format: null, output: "instance" }),
          mod.formatBody("classification", { format: null, output: null }),
          mod.formatBody("anomaly", { format: null, output: null }),
        ];
        """
    )
    assert dom_run(MODULE, code) == [{"format": "yolo"}, {"format": "masks", "output": "instance"}, {}, {}]


@needs_node
def test_boxes_offer_coco_and_yolo_starting_on_the_first_and_a_click_changes_the_choice():
    code = (
        SETUP
        + """
        const choice = mod.createFormatChoice("detection");
        const start = [choice.chosen.format, pressed(choice)];
        choice.element.querySelectorAll("button")[1].click();
        return [start, choice.chosen.format, pressed(choice)];
        """
    )
    start, chosen, after = dom_run(MODULE, code)
    assert start == ["coco", [["coco", "true"], ["yolo", "false"]]]
    assert chosen == "yolo" and after == [["coco", "false"], ["yolo", "true"]]


@needs_node
def test_shapes_offer_semantic_and_instance_outputs_and_classes_have_nothing_to_choose():
    code = (
        SETUP
        + """
        const shapes = mod.createFormatChoice("segmentation");
        shapes.element.querySelectorAll("button")[1].click();
        const plain = mod.createFormatChoice("classification");
        const anomaly = mod.createFormatChoice("anomaly");
        const sets = mod.createFormatChoice("classification", true);
        return [shapes.chosen, plain.chosen, plain.element.querySelectorAll("button").length,
                plain.element.textContent.includes("folders"),
                  anomaly.element.textContent.includes("anomaly"), sets.element.textContent.includes("sets")];
        """
    )
    shapes, plain, buttons, folders, anomaly, sets = dom_run(MODULE, code)
    assert shapes == {"format": None, "output": "instance"} and plain == {"format": None, "output": None}
    assert buttons == 0 and folders and anomaly and sets


@needs_node
def test_the_remembered_format_is_offered_again_and_an_unknown_one_falls_back_to_the_default():
    code = (
        SETUP
        + """
        mod.rememberFormat({ format: "yolo", output: null });
        mod.rememberFormat({ format: null, output: "instance" });
        const boxes = mod.createFormatChoice("detection").chosen.format;
        const shapes = mod.createFormatChoice("segmentation").chosen.output;
        localStorage.setItem("cl.training_set_format", "bogus");
        return [boxes, shapes, mod.createFormatChoice("detection").chosen.format];
        """
    )
    assert dom_run(MODULE, code) == ["yolo", "instance", "coco"]


@needs_node
def test_an_empty_folder_is_refused_in_the_field_without_calling_the_server():
    code = (
        SETUP
        + """
        const field = mod.createFolderField("out", "p1");
        field.input.value = "   ";
        const job = await mod.sendToFolder(field, "/api/x", { format: "coco" });
        const sent = calls.length;
        const browse = field.element.querySelector("#out-picker-browse")?.textContent;
        document.body.append(field.element);
        field.element.querySelector("#out-picker-browse").click();
        const newFolder = document.querySelector("#out-picker-new").hidden;
        const invalid = field.input.getAttribute("aria-invalid");
        return [job, sent, field.error.textContent, invalid, browse, newFolder];
        """
    )
    assert dom_run(MODULE, code) == [None, 0, "ui.export.folder.empty", "true", "ui.browse.button", False]


@needs_node
def test_a_folder_is_sent_trimmed_with_the_body_remembered_and_the_job_returned():
    code = (
        SETUP
        + """
        routes["POST /api/x"] = { id: "j1" };
        const field = mod.createFolderField("out", "p1");
        field.input.value = "  D:/sets/one  ";
        const job = await mod.sendToFolder(field, "/api/x", { format: "coco" });
        return [job, calls[0].body, localStorage.getItem("cl.export_folder:p1")];
        """
    )
    job, body, kept = dom_run(MODULE, code)
    assert job == {"id": "j1"} and kept == "D:/sets/one"
    assert body == {"format": "coco", "folder": "D:/sets/one", "confirmed": False}


@needs_node
def test_a_system_folder_is_confirmed_by_sending_the_same_path_a_second_time():
    code = (
        SETUP
        + """
        let answers = [{ status: 409, data: { code: "folder_is_system", detail: "system" } }, { id: "j2" }];
        routes["POST /api/x"] = () => answers.shift();
        const field = mod.createFolderField("out", "p1");
        field.input.value = "C:/Windows";
        const first = await mod.sendToFolder(field, "/api/x", {});
        const written = field.error.textContent;
        const second = await mod.sendToFolder(field, "/api/x", {});
        return [first, written, second, calls.map((call) => call.body.confirmed), field.error.textContent];
        """
    )
    assert dom_run(MODULE, code) == [None, "system", {"id": "j2"}, [False, True], ""]


@needs_node
def test_a_refusal_not_about_the_folder_goes_to_the_general_line_and_leaves_the_field_valid():
    code = (
        SETUP
        + """
        let answers = [
          { status: 422, data: { code: "no_results_to_export", detail: "none" } },
          { status: 409, data: { code: "export_folder_not_empty", detail: "used" } },
        ];
        routes["POST /api/x"] = () => answers.shift();
        const field = mod.createFolderField("out", "p1");
        field.input.value = "D:/sets/one";
        const invalid = () => field.input.getAttribute("aria-invalid");
        const lines = () => [field.general.textContent, field.error.textContent, invalid()];
        await mod.sendToFolder(field, "/api/x", {});
        const first = lines();
        await mod.sendToFolder(field, "/api/x", {});
        return [first, lines()];
        """
    )
    assert dom_run(MODULE, code) == [["none", "", None], ["", "used", "true"]]


@needs_node
def test_enter_in_the_folder_field_presses_the_primary_button_of_the_open_dialog():
    code = (
        SETUP
        + """
        const dialog = document.createElement("dialog");
        dialog.setAttribute("open", "");
        const foot = document.createElement("div");
        foot.className = "dialog-foot";
        const button = document.createElement("button");
        button.className = "btn btn-primary";
        let clicks = 0;
        button.addEventListener("click", () => { clicks += 1; });
        foot.append(button);
        dialog.append(foot);
        document.body.append(dialog);
        const field = mod.createFolderField("out", "p1");
        const enter = Object.assign(new Event("keydown", { cancelable: true }), { key: "Enter" });
        field.input.dispatchEvent(enter);
        return [clicks, enter.defaultPrevented];
        """
    )
    assert dom_run(MODULE, code) == [1, True]


@needs_node
def test_each_project_starts_with_the_folder_it_used_last_and_never_the_one_of_another():
    code = (
        SETUP
        + """
        routes["POST /api/x"] = { id: "j1" };
        const field = mod.createFolderField("out", "p1");
        field.input.value = "D:/sets/one";
        await mod.sendToFolder(field, "/api/x", {});
        const value = (id) => mod.createFolderField("out", id).input.getAttribute("value");
        return [value("p1"), value("p2"), mod.exportFolderKey("p2")];
        """
    )
    assert dom_run(MODULE, code) == ["D:/sets/one", "", "export_folder:p2"]
