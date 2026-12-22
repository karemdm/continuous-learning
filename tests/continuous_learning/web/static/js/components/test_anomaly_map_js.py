# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_css, read_label_screen

MODULE = ("components", "anomaly-map.js")

PAGE = """
const requests = [];
let refusal = null;
globalThis.fetch = async (url) => {
  requests.push(String(url));
  const data = refusal ?? { grid: [1, 2], values: [0.1, 0.9] };
  return { ok: refusal === null, status: refusal === null ? 200 : 404, json: async () => data, headers: new Headers() };
};
globalThis.getComputedStyle = () => ({ getPropertyValue: () => "#000000" });
globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };
Element.prototype.getContext = () => ({ putImageData() {} });
const changes = [];
const blocked = [];
const build = (hasVersion = () => true) => {
  const layer = document.createElement("div");
  const where = mod.createAnomalyMap({ projectId: "p1", base: "/api/projects/p1", layer,
    onChange: (state) => changes.push(state), onBlocked: (text) => blocked.push(text), hasVersion });
  return { where, canvas: layer.querySelector("canvas") };
};
"""


@needs_node
def test_show_where_is_off_by_default_remembered_per_project_and_draws_the_map_once_on():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { where, canvas } = build();
        await where.setImage("i1");
        const first = { on: where.isOn(), hidden: canvas.hidden, legend: where.legend.hidden };
        await where.toggle();
        const remembered = localStorage.getItem("cl.where_p1");
        const again = build().where;
        return { first, stored: remembered, on: where.isOn(), drawn: [canvas.hidden, canvas.width, canvas.height],
          again: again.isOn(), requests };
        """,
    )
    assert shown["first"] == {"on": False, "hidden": True, "legend": True}
    assert shown["stored"] == "on" and shown["on"] is True and shown["again"] is True
    assert shown["drawn"] == [False, 2, 1]
    assert shown["requests"] == ["/api/projects/p1/maps/i1", "/api/projects/p1/maps/i1"]


@needs_node
def test_show_where_does_not_toggle_without_a_map_and_says_why():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { where } = build();
        const out = {};
        refusal = { code: "no_anomaly_map", params: { reason: "kept_to_measure" } };
        await where.setImage("i1");
        out.reason = changes.at(-1);
        await where.toggle();
        out.afterKept = [where.isOn(), blocked.at(-1), localStorage.getItem("cl.where_p1")];
        refusal = { code: "no_anomaly_map", params: { reason: "something_else" } };
        await where.setImage("i2");
        out.unknown = changes.at(-1).reason;
        await where.setImage(null);
        out.noImage = changes.at(-1).reason;
        out.texts = ["kept_to_measure", "no_version", "labeled", "no_map", "other"].map((key) => where.reasonKey(key));
        return out;
        """,
    )
    assert shown["reason"] == {"on": False, "reason": "kept_to_measure"}
    assert shown["afterKept"] == [False, "ui.anomaly.where.kept_to_measure", None]
    assert shown["unknown"] == "no_map" and shown["noImage"] == "no_map"
    assert shown["texts"] == [
        "ui.anomaly.where.kept_to_measure",
        "ui.anomaly.where.no_version",
        "ui.anomaly.where.labeled",
        "ui.anomaly.where.no_map",
        "ui.anomaly.where.no_map",
    ]


@needs_node
def test_the_anomaly_map_is_not_asked_for_before_the_first_version():
    # every image logged a 404 no_anomaly_map in the console of a project with no version
    shown = dom_run(
        MODULE,
        PAGE
        + """
        let version = false;
        const { where } = build(() => version);
        await where.setImage("i1");
        const before = [requests.length, changes.at(-1).reason];
        version = true;
        await where.setImage("i1");
        return { before, after: requests.length };
        """,
    )
    assert shown == {"before": [0, "no_version"], "after": 1}


@needs_node
def test_the_defect_region_is_on_by_default_shows_the_mask_and_says_why_it_is_disabled():
    shown = dom_run(
        ("components", "anomaly-region.js"),
        """
        const changes = [];
        const blocked = [];
        const layer = document.createElement("div");
        const region = mod.createAnomalyRegion({ projectId: "p1", layer,
          onChange: (state) => changes.push(state), onBlocked: (text) => blocked.push(text) });
        const picture = layer.querySelector("img");
        const out = { on: region.isOn() };
        region.setImage({ id: "i1", masks: 0 });
        region.toggle();
        out.blocked = [blocked, region.isOn(), picture.hidden];
        region.setImage({ id: "i2", masks: 1 });
        out.shown = [picture.hidden, picture.src, changes.at(-1)];
        region.toggle();
        out.off = [region.isOn(), picture.hidden, localStorage.getItem("cl.region_p1")];
        region.toggle();
        picture.dispatchEvent(new Event("error"));
        out.broken = [picture.hidden, changes.at(-1)];
        return out;
        """,
    )
    assert shown["on"] is True
    assert shown["blocked"] == [["ui.anomaly.region.none"], True, True]
    assert shown["shown"] == [
        False,
        "/api/projects/p1/images/i2/defect-region.png",
        {"on": True, "available": True, "empty": False},
    ]
    assert shown["off"] == [False, True, "off"]
    assert shown["broken"] == [True, {"on": True, "available": False, "empty": False}]


def test_the_label_screen_wires_show_where_and_the_defect_region_to_its_layers_rail_and_keys():
    screen = read_label_screen()
    assert 'pageKey("label.where")' in screen and 'canvas.layer("heatmap")' in screen
    assert 'rail.setPressed("where", on && reason === null)' in screen and "rail.setDisabled" in screen
    assert 'canvas.layer("labels")' in screen and "region?.setImage(image)" in screen
    assert 'pageKey("label.region")' in screen and "hasVersion: () => s.loadedModel !== null," in screen
    assert ".canvas-layer .anomaly-region" in read_label_css()
    assert (
        'setScreenVariant(s.project.id, "label", s.project.type === ANOMALY ? "label_anomaly" : s.multi'
        in screen
    )
    assert '{ id: "region", icon: "eye", label: "ui.anomaly.region.label"' in screen
    assert 'empty ? "ui.anomaly.region.empty_label" : "ui.anomaly.region.label"' in screen


@needs_node
def test_the_legend_writes_its_words_again_when_asked():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { where } = build();
        where.legend.querySelector(".legend-title").textContent = "old";
        where.legend.querySelector(".legend-note").textContent = "old";
        where.refresh();
        return [...where.legend.querySelectorAll("span")].map((item) => item.textContent);
        """,
    )
    assert shown == [
        "ui.anomaly.where.legend",
        "ui.anomaly.where.low",
        "ui.anomaly.where.high",
        "ui.anomaly.where.note",
    ]


@needs_node
def test_the_opacity_of_the_map_starts_low_and_is_remembered_per_project():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { where, canvas } = build();
        const slider = where.legend.querySelector("input[type=range]");
        const start = [canvas.style.getPropertyValue("--heat-opacity"), slider.value];
        slider.value = "70";
        slider.dispatchEvent(new Event("input"));
        const again = build();
        return {
          start,
          moved: canvas.style.getPropertyValue("--heat-opacity"),
          kept: again.canvas.style.getPropertyValue("--heat-opacity"),
          output: again.where.legend.querySelector("output").textContent,
          label: again.where.legend.querySelector("label").textContent,
        };
        """,
    )
    assert shown == {
        "start": ["0.4", "40"],
        "moved": "0.7",
        "kept": "0.7",
        "output": "70%",
        "label": "ui.anomaly.where.opacity",
    }
