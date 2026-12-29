# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("components", "geometry-strip.js")

SETUP = """
const region = document.createElement("div");
region.setAttribute("id", "toasts");
document.body.append(region);
globalThis.MutationObserver = class { observe() {} disconnect() {} };
const asked = [];
let ignored = false;
globalThis.fetch = async (url, init) => {
  asked.push([init?.method ?? "GET", String(url), init?.body ? JSON.parse(init.body) : null]);
  const issues = [{ object_id: "b1", kind: "duplicate", values: { other: "b2", iou: 0.9 }, ignored }];
  if (init?.method === "POST") ignored = String(url).endsWith("/ignore");
  return { ok: true, status: 200, headers: new Headers(), json: async () => ({ issues }) };
};
const page = document.createElement("main");
const work = document.createElement("div");
work.setAttribute("id", "label-work");
const top = document.createElement("div");
top.className = "label-stage-top";
page.append(top, work);
document.body.append(page);
const fixed = [];
const s = {
  base: "/api/projects/p1/types/detection", signal: new AbortController().signal,
  q: (selector) => page.querySelector(selector),
  canvas: { element: document.createElement("div"), layer: () => work, zoom: () => 1, frame: () => undefined },
  editor: { boxes: () => [{ id: "b1", class_id: "c1", bbox: [0, 0, 0.5, 0.5] }, { id: "b2", class_id: "c1", bbox: [0, 0, 0.5, 0.5] }] },
  byId: new Map([["c1", { name: "Cat" }]]),
  onGeometryFix: (id) => fixed.push(id),
};
"""


@needs_node
def test_the_geometry_strip_sits_under_the_name_line_and_fix_selects_the_object():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.buildGeometryStrip(s);
        await mod.readIssues(s, "i1");
        const strip = page.querySelector(".geo-strip");
        strip.querySelector(".geo-fix").click();
        return {
          after: strip.parentNode === top, hidden: strip.hidden, text: strip.querySelector(".geo-text").textContent,
          outlined: work.querySelectorAll(".geo-box").length, fixed, asked,
        };
        """,
    )
    assert shown["after"] is True and shown["hidden"] is False
    assert shown["text"] == "ui.checks.kind.duplicate" and shown["outlined"] == 2
    assert shown["fixed"] == ["b1"]
    assert shown["asked"] == [["GET", "/api/projects/p1/types/detection/geometry-issues/i1", None]]


@needs_node
def test_ignore_this_has_undo_and_never_writes_a_label():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.buildGeometryStrip(s);
        await mod.readIssues(s, "i1");
        const strip = page.querySelector(".geo-strip");
        strip.querySelector(".geo-ignore").click();
        await tick();
        await tick();
        const hidden = [strip.hidden, strip.classList.contains("is-quiet"), strip.querySelector(".geo-text").textContent];
        const undo = region.querySelector(".btn-tertiary");
        const label = undo.textContent;
        undo.click();
        await tick();
        await tick();
        return { hidden, label, back: strip.hidden, asked: asked.map(([method, url]) => `${method} ${url.split("/types/detection")[1]}`) };
        """,
    )
    # an ignored issue leaves a quiet line that says so, never the sentence of the issue
    assert shown["hidden"] == [False, True, "ui.checks.only_ignored"]
    assert shown["label"] == "ui.label.undo" and shown["back"] is False
    assert shown["asked"] == [
        "GET /geometry-issues/i1",
        "POST /geometry-issues/ignore",
        "GET /geometry-issues/i1",
        "POST /geometry-issues/unignore",
        "GET /geometry-issues/i1",
    ]


def test_the_geometry_checks_reach_label_data_and_settings():
    """The strip in Label, the chip in Data, the report and the Settings section are wired in whole screens; the parts are run above."""
    screen = read_static("js", "components", "boxes", "box-screen.js")
    assert "buildGeometryStrip(s);" in screen and "buildIssuesFilter(s);" in screen
    assert 'setTool(s, "select");' in screen and "s.editor.select(id);" in screen
    assert "readIssues(s, imageId);" in read_static("js", "components", "boxes", "box-marks.js")
    flags = read_static("js", "components", "data", "data-flags.js")
    assert "isObjectType(s.project.type)" in flags and '"ui.checks.chip"' in flags
    assert '{ geometry_issues: "true" }' in read_static("js", "components", "image-flags.js")
    report = read_static("js", "components", "labeled-report.js")
    assert (
        'withQueryKey(window.location.hash, "issues", "1")' in report
        and "geometryFigure(labels.geometry)" in report
    )
    assert "readCounts(s)" in read_static(
        "js", "components", "data", "data-import.js"
    )  # the chip counts an import
    assert 'mountCheckSettings(q("#project-checks"), s.project);' in read_static("js", "pages", "project.js")
    assert ".geo-strip {" in read_static("css", "checks.css")


@needs_node
def test_a_very_small_object_reads_under_its_limit():
    shown = dom_run(
        MODULE,
        """
        return [mod.areaUnderLimit(0.00046, 0.0005), mod.areaUnderLimit(0.000499, 0.0005), mod.areaUnderLimit(0.0003, 0.0005),
          mod.shareText(0.0005)];
        """,
    )
    assert shown == ["0.046%", "0.0499%", "0.03%", "0.05%"]


@needs_node
def test_an_ignored_issue_can_be_shown_again_from_the_strip():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.buildGeometryStrip(s);
        await mod.readIssues(s, "i1");
        const strip = page.querySelector(".geo-strip");
        strip.querySelector(".geo-ignore").click();
        await tick();
        await tick();
        const toggle = strip.querySelector(".geo-toggle");
        const quiet = [toggle.hidden, toggle.textContent, strip.querySelector(".geo-ignore").hidden];
        toggle.click();
        const listed = [strip.querySelector(".geo-text").textContent, strip.querySelector(".geo-fix").hidden,
          strip.querySelector(".geo-ignore").textContent, toggle.getAttribute("aria-pressed")];
        strip.querySelector(".geo-ignore").click();
        await tick();
        await tick();
        return { quiet, listed, back: [strip.classList.contains("is-quiet"), toggle.hidden], last: asked.at(-2)[1].split("/").at(-1) };
        """,
    )
    assert shown["quiet"] == [False, "ui.checks.show_ignored", True]
    assert shown["listed"] == ["ui.checks.kind.duplicate", True, "ui.checks.unignore", "true"]
    assert shown["back"] == [False, True]
    assert shown["last"] == "unignore"


@needs_node
def test_the_strip_keeps_its_room_while_the_next_image_is_read_and_never_shows_the_issues_of_the_last_one():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.buildGeometryStrip(s);
        await mod.readIssues(s, "i1");
        const strip = page.querySelector(".geo-strip");
        const look = () => [strip.hidden, strip.classList.contains("is-waiting")];
        const shown = look();
        // the next image: its objects are on screen (the ids repeat) but its issues are not read yet
        const next = mod.readIssues(s, "i2");
        mod.paintGeometry(s);
        const reading = look();
        const outlined = work.querySelectorAll(".geo-box").length;
        await next;
        const read = look();
        globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(), json: async () => ({ issues: [] }) });
        await mod.readIssues(s, "i3");
        return { shown, reading, outlined, read, clean: look() };
        """,
    )
    assert shown["shown"] == [False, False]
    # the strip keeps its room, empty, until the issues of the next image are read: the image does not jump
    assert shown["reading"] == [False, True] and shown["outlined"] == 0
    assert shown["read"] == [False, False]
    # an image with no issue hides the strip once they are read
    assert shown["clean"] == [True, False]


@needs_node
def test_a_box_gets_a_frame_a_polygon_its_contour_and_a_mask_four_corners():
    shown = dom_run(
        MODULE,
        """
        const bbox = [0.2, 0.4, 0.5, 0.25];
        const box = mod.markOf({ bbox }, false);
        const polygon = mod.markOf({ bbox, kind: "polygon", points: [[0.2, 0.4], [0.7, 0.4], [0.45, 0.65]] }, true);
        const mask = mod.markOf({ bbox, kind: "mask" }, false);
        return { box: box.className, polygon: polygon.className, d: polygon.querySelector(".geo-line").getAttribute("d"),
          mask: mask.className };
        """,
    )
    assert shown["box"] == "geo-box"
    assert shown["polygon"] == "geo-shape geo-box-other"
    assert shown["d"] == "M0 0L1000 0L500 1000Z"
    assert shown["mask"] == "geo-box geo-corners"
    css = read_static("css", "checks.css")
    assert ".geo-box.geo-corners {" in css and ".geo-box-other .geo-line { stroke-dasharray:" in css


@needs_node
def test_the_next_issue_moves_a_zoomed_view_to_its_object():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const framed = [];
        let zoom = 1;
        Object.assign(s.canvas, { zoom: () => zoom, frame: (area) => framed.push(area) });
        s.editor.boxes = () => [{ id: "b1", class_id: "c1", bbox: [0, 0, 0.1, 0.1] }, { id: "b2", class_id: "c1", bbox: [0.5, 0.5, 0.1, 0.1] }];
        globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(), json: async () => ({ issues: [
          { object_id: "b1", kind: "tiny", values: { share: 0.0003, limit: 0.0005 }, ignored: false },
          { object_id: "b2", kind: "tiny", values: { share: 0.0003, limit: 0.0005 }, ignored: false },
        ] }) });
        mod.buildGeometryStrip(s);
        await mod.readIssues(s, "i1");
        const next = page.querySelector(".geo-next");
        next.click();  // fitted: the view stays
        zoom = 3;
        next.click();
        return framed;
        """,
    )
    assert shown == [[0, 0, 0.1, 0.1]]
