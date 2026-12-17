from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "check-settings.js")

SETUP = """
const calls = [];
let respond = () => ({});
globalThis.fetch = async (path, init = {}) => {
  calls.push({ path, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : null });
  const out = respond(path, init);
  const status = out?.status ?? 200;
  return { status, ok: status < 400, headers: { get: () => null }, json: async () => out?.body ?? out };
};
const saved = {
  limits: { min_area: 0.01, duplicate_iou: 0.5, island_pixels: 20, island_count: 3 },
  defaults: { min_area: 0.005, duplicate_iou: 0.9, island_pixels: 10, island_count: 5 },
};
respond = (path, init) => (init.method === "PUT"
  ? { limits: JSON.parse(init.body), defaults: saved.defaults } : saved);
const field = (key) => mod.FIELDS.find((item) => item.key === key);
const detection = { id: "p1", type: "detection" };
const mount = async (project = detection) => {
  const host = document.createElement("section");
  await mod.mountCheckSettings(host, project);
  return host;
};
const input = (host, key) => host.querySelector(`#check-${key}`);
const set = (host, key, text) => { input(host, key).value = text; };
const status = (host) => host.querySelector(".check-status").textContent;
const press = async (host, selector) => { host.querySelector(selector).click(); await tick(); await tick(); };
"""


@needs_node
def test_a_stored_fraction_is_shown_in_the_unit_of_its_field_without_rounding_noise():
    script = (
        SETUP
        + """
    return [
      mod.shownValue(field("min_area"), 0.0125), mod.shownValue(field("min_area"), 0.07),
      mod.shownValue(field("duplicate_iou"), 0.5), mod.shownValue(field("island_count"), 3),
    ];
    """
    )
    assert dom_run(MODULE, script) == ["1.25", "7", "0.5", "3"]


@needs_node
def test_a_typed_value_is_converted_back_with_a_comma_or_a_point_as_the_separator():
    script = (
        SETUP
        + """
    const area = field("min_area");
    return [mod.readValue(area, "1,5"), mod.readValue(area, " 2.5 "), mod.readValue(field("duplicate_iou"),
      "0.75")];
    """
    )
    assert dom_run(MODULE, script) == [0.015, 0.025, 0.75]


@needs_node
def test_a_value_that_is_empty_not_a_number_out_of_range_or_not_whole_is_refused():
    script = (
        SETUP
        + """
    const area = field("min_area");
    const pixels = field("island_pixels");
    return [
      mod.readValue(area, ""), mod.readValue(area, "abc"), mod.readValue(area, "-1"), mod.readValue(area,
        "101"),
      mod.readValue(pixels, "2.5"), mod.readValue(pixels, "0"), mod.readValue(pixels, "7"),
        mod.readValue(area, "0"),
    ];
    """
    )
    assert dom_run(MODULE, script) == [None, None, None, None, None, None, 7, 0]


@needs_node
def test_the_fields_shown_depend_on_the_annotation_types_of_the_project():
    script = (
        SETUP
        + """
    const keys = (project) => mod.fieldsOf(project).map((item) => item.key);
    return {
      boxes: keys({ type: "detection" }), shapes: keys({ type: "segmentation" }),
        plain: keys({ type: "classification" }),
      both: keys({ type: "detection", typeList: [{ id: "classification" }, { id: "detection" },
        { id: "segmentation" }] }),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "boxes": ["min_area", "duplicate_iou"],
        "shapes": ["min_area", "island_pixels", "island_count"],
        "plain": [],
        "both": ["min_area", "duplicate_iou", "island_pixels", "island_count"],
    }


@needs_node
def test_a_project_without_checks_leaves_the_section_hidden_and_empty():
    script = (
        SETUP
        + """
    const host = await mount({ id: "p1", type: "classification" });
    return { hidden: host.hidden, children: host.childNodes.length, calls: calls.length };
    """
    )
    assert dom_run(MODULE, script) == {"hidden": True, "children": 0, "calls": 0}


@needs_node
def test_the_section_reads_the_stored_limits_into_one_input_per_field():
    script = (
        SETUP
        + """
    const host = await mount();
    return {
      hidden: host.hidden, url: calls[0].path, labelled: host.getAttribute("aria-labelledby"),
      area: input(host, "min_area").value, iou: input(host, "duplicate_iou").value,
      pixels: input(host, "island_pixels"), hint: host.querySelector("#check-min_area-hint").textContent,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["hidden"] is False and found["url"] == "/api/projects/p1/geometry-checks"
    assert found["labelled"] == "project-checks-title"
    assert (found["area"], found["iou"]) == ("1", "0.5")
    assert found["pixels"] is None and found["hint"] == "ui.checks.settings.min_area_default"


@needs_node
def test_saving_sends_the_edited_values_with_the_limits_of_the_fields_the_project_lacks():
    script = (
        SETUP
        + """
    const host = await mount();
    set(host, "min_area", "2");
    set(host, "duplicate_iou", "0.8");
    await press(host, ".btn-primary");
    return { put: calls.at(-1), status: status(host), shown: input(host, "min_area").value };
    """
    )
    found = dom_run(MODULE, script)
    assert found["put"]["method"] == "PUT"
    assert found["put"]["body"] == {
        "min_area": 0.02,
        "duplicate_iou": 0.8,
        "island_pixels": 20,
        "island_count": 3,
    }
    assert found["status"] == "ui.checks.settings.saved" and found["shown"] == "2"


@needs_node
def test_an_invalid_value_sends_nothing_marks_the_field_and_moves_the_focus_to_it():
    script = (
        SETUP
        + """
    const host = await mount();
    set(host, "duplicate_iou", "7");
    await press(host, ".btn-primary");
    return {
      puts: calls.filter((c) => c.method === "PUT").length, status: status(host),
      invalid: input(host, "duplicate_iou").hasAttribute("aria-invalid"),
      fine: input(host, "min_area").hasAttribute("aria-invalid"),
      focused: document.activeElement === input(host, "duplicate_iou"),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "puts": 0,
        "status": "ui.checks.settings.wrong",
        "invalid": True,
        "fine": False,
        "focused": True,
    }


@needs_node
def test_reset_sends_the_defaults_and_shows_them():
    script = (
        SETUP
        + """
    const host = await mount();
    await press(host, ".btn-secondary");
    return { body: calls.at(-1).body, area: input(host, "min_area").value, iou: input(host,
      "duplicate_iou").value };
    """
    )
    found = dom_run(MODULE, script)
    assert found["body"] == {"min_area": 0.005, "duplicate_iou": 0.9, "island_pixels": 10, "island_count": 5}
    assert (found["area"], found["iou"]) == ("0.5", "0.9")


@needs_node
def test_a_refused_save_writes_the_error_and_leaves_the_buttons_usable():
    script = (
        SETUP
        + """
    const host = await mount();
    respond = () => ({ status: 422, body: { code: "unknown", params: {}, detail: "Out of range" } });
    await press(host, ".btn-primary");
    return { status: status(host),
      disabled: [...host.querySelectorAll(".check-actions button")].map((b) => b.disabled) };
    """
    )
    assert dom_run(MODULE, script) == {"status": "Out of range", "disabled": [False, False]}


@needs_node
def test_a_failed_read_of_the_limits_is_written_in_the_status_line():
    script = (
        SETUP
        + """
    respond = () => ({ status: 500, body: { code: "unknown", params: {},
      detail: "Cannot read the checks" } });
    const host = await mount();
    return { status: status(host), area: input(host, "min_area").value };
    """
    )
    assert dom_run(MODULE, script) == {"status": "Cannot read the checks", "area": ""}
