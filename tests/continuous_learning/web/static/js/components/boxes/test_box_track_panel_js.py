# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-track-panel.js")


@needs_node
def test_the_choices_join_the_tracks_of_the_video_and_of_the_boxes_on_screen():
    shown = dom_run(
        MODULE,
        """
        const known = [{ track: 4, class_id: "car" }, { track: 1, class_id: "bus" }];
        const boxes = [{ track: 9, class_id: "car" }, { track: 4, class_id: "car" }, {}];
        return [mod.trackChoices(known, boxes).map((item) => item.track), mod.newTrack(5, boxes), mod.newTrack(12, boxes),
          mod.fillReport({ filled: 3, skipped: 0, failed: 0 }), mod.fillReport({ filled: 0, skipped: 2, failed: 1 })];
        """,
    )
    assert shown[:3] == [[1, 4, 9], 10, 12]
    assert shown[3] == "ui.boxes.track.done"
    assert shown[4] == "ui.boxes.track.done ui.boxes.track.skipped ui.boxes.track.failed"


@needs_node
def test_the_track_of_the_selected_box_shows_on_a_frame_and_a_choice_gives_it():
    shown = dom_run(
        MODULE,
        """
        mockApi({ "GET /api/projects/p/types/detection/videos/v/tracks": { tracks: [{ track: 2, class_id: "car", keyframes: [0, 9], filled: 0 }], next_track: 3 } });
        const given = [];
        const confirmedIds = [];
        const filled = [];
        const panel = mod.createTrackPanel({ projectId: "p", type: "detection", nameOf: (id) => id,
          onTrack: (id, track) => given.push([id, track]), onConfirm: (id) => confirmedIds.push(id), onFill: (track) => filled.push(track) });
        document.body.append(panel.element);
        const box = { id: "b1", class_id: "car", bbox: [0, 0, 0.1, 0.1], track: 2, interpolated: true };
        await panel.load({ id: "photo", video: null });
        panel.show(box, [box]);
        const photo = panel.element.hidden;
        await panel.load({ id: "f1", video: { id: "v", frame: 4 } });
        panel.show(box, [box]);
        const select = panel.element.querySelector("select");
        const options = [...select.querySelectorAll("option")].map((option) => option.value);
        const value = select.value;
        const confirm = panel.element.querySelector(".track-confirm");
        const fill = panel.element.querySelector(".track-fill");
        const buttons = [confirm.hidden, fill.hidden];
        confirm.click();
        fill.click();
        select.value = "new";
        select.dispatchEvent(new Event("change"));
        select.value = "";
        select.dispatchEvent(new Event("change"));
        panel.show({ id: "b2", class_id: "car", bbox: [0, 0, 0.1, 0.1] }, [box]);
        const plain = [confirm.hidden, fill.hidden, panel.element.querySelector(".track-note").hidden];
        panel.show(null, [box]);
        return { photo, options, value, buttons, given, confirmedIds, filled, plain, none: panel.element.hidden,
          asked: calls.map((call) => call.url) };
        """,
    )
    assert shown["photo"] is True  # nothing for an image that is not a frame of a video
    assert shown["options"] == ["", "2", "new"] and shown["value"] == "2"
    assert shown["buttons"] == [False, False]  # a filled box: Confirm, and Fill for its track
    assert shown["confirmedIds"] == ["b1"] and shown["filled"] == [2]
    assert shown["given"] == [["b1", 3], ["b1", None]]  # a new track after the last one, then none
    assert shown["plain"] == [True, True, True]  # a box without a track or a mark
    assert shown["none"] is True
    assert shown["asked"] == ["/api/projects/p/types/detection/videos/v/tracks"]
