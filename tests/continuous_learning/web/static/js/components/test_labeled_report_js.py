# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "labeled-report.js")

PAGE = """
globalThis.location = { hash: "#/p/p1/data?tab=images" };
const base = { set: 0, replaced: 0, same: 0, kept: 0, in_import: 0, unlabeled: 0, skipped: 0, missing_count: 0,
  reference: 0, classes_created: [], conflicts: [], conflicts_omitted: 0, missing: [], missing_omitted: 0 };
const boxes = { ...base, format: "coco", boxes: 0, reference_boxes: 0, complete: 0, refused: {}, refused_items: [], refused_omitted: 0 };
const shapes = { ...boxes, shapes: true, objects: 0, reference_objects: 0 };
const labels = (kind, over) => ({ ...kind, ...over });
const kinds = (list) => list.map((item) => item.kind + ":" + item.value);
const summaries = (nodes) => nodes.map((node) => node.querySelector("summary")?.textContent ?? node.textContent);
"""


@needs_node
def test_attention_is_needed_for_an_image_in_two_classes_a_missing_file_or_a_refused_box_only():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        return [mod.needsAttention(null), mod.needsAttention(base), mod.needsAttention({ ...base, kept: 5, replaced: 2 }),
          mod.needsAttention({ ...base, in_import: 1 }), mod.needsAttention({ ...base, missing_count: 2 }),
          mod.needsAttention({ ...boxes, refused: { box_shape: 1, box_outside: 2 } })];
        """,
    )
    assert shown == [False, False, False, True, True, True]


@needs_node
def test_the_class_figures_keep_the_first_even_at_zero_and_drop_the_other_zeros():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const empty = mod.labelFigures(base).map((f) => f.label);
        const some = mod.labelFigures(labels(base, { set: 8, replaced: 2, same: 3, in_import: 1 }));
        return { empty, some: kinds(some), labels: some.map((f) => f.label) };
        """,
    )
    assert shown["empty"] == ["ui.labeled.report.labelled"]
    assert shown["some"] == ["ok:10", "ignored:3", "refused:2", "refused:1"]
    assert shown["labels"] == [
        "ui.labeled.report.labelled",
        "ui.labeled.report.same",
        "ui.labeled.report.replaced",
        "ui.labeled.report.in_import",
    ]


@needs_node
def test_a_box_import_counts_boxes_and_a_shape_import_counts_objects_with_its_own_words():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const b = mod.labelFigures(labels(boxes, { set: 4, boxes: 12, kept: 1, refused: { box_shape: 2 } }));
        const s = mod.labelFigures(labels(shapes, { set: 4, objects: 9, kept: 1, refused: { shape_kind: 2 } }));
        return { b: b.map((f) => f.label), s: s.map((f) => f.label), bValues: kinds(b), sValues: kinds(s) };
        """,
    )
    assert shown["b"] == [
        "ui.labeled.report.labelled",
        "ui.boximport.report.boxes",
        "ui.boximport.report.refused",
        "ui.boximport.report.kept",
    ]
    assert shown["bValues"] == ["ok:4", "ok:12", "refused:2", "refused:1"]
    assert shown["s"] == [
        "ui.labeled.report.labelled",
        "ui.shapeimport.report.objects",
        "ui.shapeimport.report.refused",
        "ui.shapeimport.report.kept",
    ]
    assert shown["sValues"] == ["ok:4", "ok:9", "refused:2", "refused:1"]


@needs_node
def test_the_geometry_figure_counts_issues_and_links_to_the_filtered_images_in_data():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const none = mod.geometryFigure(undefined);
        const some = mod.geometryFigure({ images: 3, issues: 5 });
        const inFigures = mod.labelFigures(labels(boxes, { set: 1, geometry: { images: 2, issues: 4 } })).at(-1);
        return { none: [none.kind, none.value], some: [some.kind, some.value, some.label, some.action.getAttribute("href")],
          link: some.action.textContent, inFigures: [inFigures.value, inFigures.label] };
        """,
    )
    assert shown["none"] == ["refused", 0]
    assert shown["some"] == ["refused", 5, "ui.checks.report", "#/p/p1/data?tab=images&issues=1"]
    assert shown["link"] == "ui.checks.report_show" and shown["inFigures"] == [4, "ui.checks.report"]


@needs_node
def test_the_details_note_created_and_empty_classes_and_flags():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const plain = mod.labelDetails(base);
        const nodes = mod.labelDetails(labels(boxes, { classes_created: ["Hail"], classes_empty: ["Rain"], flags: { occluded: 2 } }));
        return { plain: plain.length, nodes: summaries(nodes) };
        """,
    )
    assert shown["plain"] == 0
    assert shown["nodes"] == [
        "ui.labeled.report.created",
        "ui.labeled.report.empty_classes",
        "ui.boximport.report.flagged",
    ]


@needs_node
def test_every_conflict_is_listed_with_its_names_and_the_omitted_ones_are_counted():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const nodes = mod.labelDetails(labels(base, { conflicts: [
          { image: "a.jpg", kept: true, from: "Hail", to: "Snow" }, { image: "b.jpg", kept: false, from: "Snow", to: "Rain" } ],
          conflicts_omitted: 3 }));
        const list = nodes[0];
        return { count: nodes.length, summary: list.querySelector("summary").textContent,
          names: list.querySelectorAll(".refused-name").map((n) => n.textContent),
          texts: list.querySelectorAll("li > span").map((n) => n.textContent),
          more: list.querySelectorAll("li").at(-1).textContent, closed: list.open ?? false };
        """,
    )
    assert shown["count"] == 1 and shown["summary"] == "ui.labeled.report.conflicts_open"
    assert shown["names"] == ["a.jpg", "b.jpg"]
    assert shown["texts"] == ["ui.labeled.report.conflict_kept", "ui.labeled.report.conflict_replaced"]
    assert shown["more"] == "ui.report.more_not_listed" and shown["closed"] is False


@needs_node
def test_refused_boxes_missing_files_and_merged_images_get_their_own_lists():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const nodes = mod.labelDetails(labels(boxes, {
          refused: { box_shape: 1, odd: 1 }, refused_items: [{ image: "x.jpg", reason: "box_shape" }, { image: "", reason: "odd" }],
          refused_omitted: 2, missing_count: 1, missing: [""], missing_omitted: 0,
          merged: [{ image: "m.jpg", listing: 2, boxes: 3, added: 1 }] }));
        const refused = nodes.find((n) => n.querySelector("summary").textContent === "ui.boximport.report.refused_open");
        return { summaries: nodes.map((n) => n.querySelector("summary").textContent),
          names: refused.querySelectorAll(".refused-name").map((n) => n.textContent),
          reasons: refused.querySelectorAll("li > span").map((n) => n.textContent),
          more: refused.querySelectorAll("li").at(-1).textContent,
          missing: nodes.at(-1).querySelector(".refused-name").textContent };
        """,
    )
    assert shown["summaries"] == [
        "ui.boximport.report.merged_open",
        "ui.boximport.report.refused_open",
        "ui.boximport.missing",
    ]
    assert shown["names"] == ["x.jpg", "—"]
    assert shown["reasons"] == [
        "ui.boximport.report.reason.box_shape",
        "ui.boximport.report.reason.box_invalid",
    ]
    assert shown["more"] == "ui.report.more_not_listed"
    assert shown["missing"] == "?"
