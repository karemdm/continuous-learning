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


@needs_node
def test_a_keyframe_of_polygons_offers_to_follow_its_track_and_shows_the_progress_with_cancel():
    shown = dom_run(
        MODULE,
        """
        mockApi({ "GET /api/projects/p/types/segmentation/videos/v/tracks": { tracks: [{ track: 1, class_id: "cat", keyframes: [0], filled: 0 }], next_track: 2 } });
        const followed = [];
        let stopped = 0;
        const panel = mod.createTrackPanel({ projectId: "p", type: "segmentation", shaped: true, nameOf: (id) => id,
          onTrack: () => undefined, onConfirm: () => undefined, onFill: () => undefined, onFollow: (track, direction) => followed.push([track, direction]) });
        document.body.append(panel.element);
        await panel.load({ id: "f1", video: { id: "v", frame: 0 } });
        const shape = { id: "s1", kind: "polygon", class_id: "cat", bbox: [0, 0, 0.2, 0.2], points: [[0, 0], [0.2, 0], [0.2, 0.2]], track: 1 };
        panel.show(shape, [shape]);
        const q = (selector) => panel.element.querySelector(selector);
        const follow = [...panel.element.querySelectorAll(".track-follow")];
        const note = q(".track-follow-note");
        const seen = { hidden: panel.element.hidden, fill: q(".track-fill").hidden, follow: follow.map((button) => button.hidden),
          note: [note.hidden, note.textContent] };
        follow.forEach((button) => button.click());
        panel.show({ ...shape, id: "s2", kind: "mask", interpolated: true }, [shape]);
        const held = [...follow.map((button) => button.hidden), note.hidden];
        panel.progress("line", () => { stopped += 1; });
        const during = [q(".track-progress").hidden, q(".track-progress-text").textContent];
        q(".track-stop").click();
        panel.progress(null);
        return { seen, followed, held, during, stopped, after: q(".track-progress").hidden };
        """,
    )
    assert shown["seen"] == {
        "hidden": False,
        "fill": True,
        "follow": [False, False],
        "note": [False, "ui.boxes.track.follow_note"],  # says what Follow uses and that it asks first
    }  # no Fill between keyframes for shapes
    assert shown["followed"] == [[1, "backward"], [1, "forward"]]
    assert shown["held"] == [True, True, True]  # a held object is not a keyframe to follow from
    assert shown["during"] == [False, "line"] and shown["stopped"] == 1 and shown["after"] is True


@needs_node
def test_fill_is_off_until_the_track_has_two_keyframes_counting_the_frame_on_screen():
    shown = dom_run(
        MODULE,
        """
        mockApi({ "GET /api/projects/p/types/detection/videos/v/tracks": { tracks: [{ track: 1, class_id: "car", keyframes: [4], filled: 0 }], next_track: 2 } });
        const known = [{ track: 1, keyframes: [4, 9] }];
        const counts = [mod.keyframeCount(known, 1, 4, []), mod.keyframeCount(known, 1, 4, [{ track: 1 }]),
          mod.keyframeCount(known, 1, 6, [{ track: 1, interpolated: true }]), mod.keyframeCount(known, 2, 4, [{ track: 2 }])];
        const panel = mod.createTrackPanel({ projectId: "p", type: "detection", nameOf: (id) => id,
          onTrack: () => undefined, onConfirm: () => undefined, onFill: () => undefined, onFollow: () => undefined });
        document.body.append(panel.element);
        await panel.load({ id: "f4", video: { id: "v", frame: 4 } });
        const box = { id: "b1", class_id: "car", bbox: [0, 0, 0.1, 0.1], track: 1 };
        panel.show(box, [box]);
        const fill = panel.element.querySelector(".track-fill");
        const alone = [fill.hidden, fill.disabled, fill.title];
        await panel.load({ id: "f8", video: { id: "v", frame: 8 } });
        panel.show(box, [box]);
        return { counts, alone, second: [fill.disabled, fill.title] };
        """,
    )
    assert shown["counts"] == [1, 2, 2, 1]  # the frame on screen counts by its boxes, not twice
    assert shown["alone"] == [False, True, "ui.boxes.track.fill_needs"]
    assert shown["second"] == [False, "ui.boxes.track.fill_hint"]  # drawn on another frame: two keyframes


@needs_node
def test_the_keys_of_a_track_press_the_controls_of_the_selected_object_or_say_why_not():
    shown = dom_run(
        MODULE,
        """
        mockApi({ "GET /api/projects/p/types/detection/videos/v/tracks": { tracks: [{ track: 1, class_id: "car", keyframes: [0, 8], filled: 0 }], next_track: 2 } });
        const filled = [];
        const followed = [];
        const given = [];
        const panel = mod.createTrackPanel({ projectId: "p", type: "detection", nameOf: (id) => id,
          onTrack: (id, track) => given.push([id, track]), onConfirm: () => undefined, onFill: (track) => filled.push(track),
          onFollow: (track, direction) => followed.push([track, direction]) });
        document.body.append(panel.element, Object.assign(document.createElement("div"), { id: "toasts" }));
        panel.press("fill");  // nothing selected
        const none = document.querySelector("#toasts").textContent;
        await panel.load({ id: "f0", video: { id: "v", frame: 0 } });
        const box = { id: "b1", class_id: "car", bbox: [0, 0, 0.1, 0.1], track: 1 };
        panel.show(box, [box]);
        ["fill", "backward", "forward", "new"].forEach((action) => panel.press(action));
        const s = { queue: { current: () => ({ id: "f0", video: { id: "v" } }) }, say: (key) => key, tracks: panel };
        const keys = mod.trackKeys(s);
        const shaped = mod.trackKeys({ ...s, shaped: true }).map((key) => key.id);
        return { none, filled, followed, given, keys: keys.map((key) => [key.id, key.label, key.when()]), shaped };
        """,
    )
    assert shown["none"].endswith("ui.boxes.track.key_needs")
    assert shown["filled"] == [1] and shown["followed"] == [[1, "backward"], [1, "forward"]]
    assert shown["given"] == [["b1", 2]]  # a new track after the last one of the video
    assert shown["keys"][0] == ["label.track_new", "Shift + O", True]
    assert "label.track_fill" not in shown["shaped"]  # polygons and masks are not filled between keyframes
