# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "object-tracks.js")


@needs_node
def test_a_box_reads_and_sends_its_track_and_its_mark():
    shown = dom_run(
        MODULE,
        """
        return [mod.trackRead({ track: 3, interpolated: true }), mod.trackRead({ track: 0, interpolated: "yes" }), mod.trackRead({}),
          mod.trackBody({ track: 3, interpolated: true }), mod.trackBody({})];
        """,
    )
    assert shown == [
        {"track": 3, "interpolated": True},
        {},
        {},
        {"track": 3, "interpolated": True},
        {"track": 0, "interpolated": False},  # 0 takes a track away
    ]


@needs_node
def test_a_filled_box_a_person_edits_loses_its_mark_and_the_others_keep_it():
    shown = dom_run(
        MODULE,
        """
        const before = [
          { id: "a", class_id: "c1", bbox: [0.1, 0.1, 0.2, 0.2], track: 1, interpolated: true },
          { id: "b", class_id: "c1", bbox: [0.5, 0.5, 0.2, 0.2], track: 2, interpolated: true },
          { id: "c", class_id: "c1", bbox: [0.3, 0.3, 0.2, 0.2], track: 3, interpolated: true },
        ];
        const next = [
          { ...before[0], bbox: [0.2, 0.1, 0.2, 0.2] },
          before[1],
          { ...before[2], class_id: "c2" },
          { id: "d", class_id: "c1", bbox: [0, 0, 0.1, 0.1], interpolated: true },
        ];
        return [mod.settled(before, next).map((box) => box.interpolated ?? false), mod.withTrack(before[0], null).track ?? null,
          mod.withTrack({ id: "x" }, 4).track, mod.confirmed(before[1]).interpolated ?? null];
        """,
    )
    assert shown[0] == [False, True, False, False]  # moved, untouched, reclassified, new
    assert shown[1:] == [None, 4, None]


@needs_node
def test_the_track_is_said_in_words_short_and_long():
    shown = dom_run(
        MODULE,
        """
        const words = (key, values = {}) => `${key.replace("ui.boxes.track.", "")}${values.track ?? ""}`;
        return [mod.trackText({ track: 5 }, words, true), mod.trackText({ track: 5, interpolated: true }, words), mod.trackText({}, words)];
        """,
    )
    assert shown == ["mark5", "named5, filled", ""]


@needs_node
def test_a_held_shape_loses_its_mark_when_a_vertex_moves_or_its_pixels_change():
    shown = dom_run(
        MODULE,
        """
        const before = [
          { id: "p", kind: "polygon", class_id: "c", bbox: [0, 0, 1, 1], points: [[0, 0], [1, 0], [1, 1], [0.5, 0.5]], track: 1, interpolated: true },
          { id: "m", kind: "mask", class_id: "c", bbox: [0, 0, 1, 1], png: "m.png", track: 2, interpolated: true },
          { id: "k", kind: "mask", class_id: "c", bbox: [0, 0, 1, 1], png: "k.png", track: 3, interpolated: true },
        ];
        const next = [{ ...before[0], points: [[0, 0], [1, 0], [1, 1], [0.4, 0.5]] }, { ...before[1], png: "m2.png" }, before[2]];
        return mod.settled(before, next).map((shape) => shape.interpolated ?? false);
        """,
    )
    assert shown == [False, False, True]  # a vertex inside moved, the pixels changed, untouched
