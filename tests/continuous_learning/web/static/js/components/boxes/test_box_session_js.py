# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.page_helpers import needs_node, node_json, node_run

MODULE = ("components", "boxes", "box-session.js")

SERVER = """
const requests = [];
const events = [];
let conflict = false;
globalThis.fetch = async (url, init = {}) => {
  const body = JSON.parse(init.body);
  requests.push([init.method, String(url), body]);
  if (conflict) {
    const params = { current: { rev: 9, objects: [] } };
    return { ok: false, status: 409, json: async () => ({ code: "label_conflict", params }), headers: new Headers() };
  }
  return { ok: true, status: 200, json: async () => ({ rev: body.rev + 1, objects: [] }), headers: new Headers() };
};
const session = mod.createBoxSession({
  projectId: "p", type: "detection", delay: 1e9, onSave: () => undefined,
  onSaved: (imageId, saved) => events.push(["saved", imageId, saved.rev]),
  onConflict: (imageId, theirs, mine, base) => events.push(["conflict", imageId, theirs.rev, base.rev]),
});
"""


@needs_node
def test_the_box_session_saves_the_whole_image_with_its_revision_and_hands_a_conflict_over():
    shown = node_run(
        MODULE,
        SERVER
        + """
        const box = { id: "o1", kind: "box", class: "c1", bbox: [0.1, 0.1, 0.2, 0.2] };
        session.adopt("i1", { rev: 4, complete: false, absent: [], objects: [box] });
        const base = session.state("i1");
        // the server rounds to 1e-6: the screen keeps the same values
        session.change("i1", { ...base, boxes: [{ ...base.boxes[0], bbox: [0.12345678, 0.1, 0.2, 0.2] }] });
        const onScreen = session.state("i1").boxes[0].bbox[0];
        await session.flush();
        conflict = true;
        session.change("i1", { ...session.state("i1"), complete: true });
        await session.flush();
        return { onScreen, requests, events };
        """,
    )
    assert shown["onScreen"] == 0.123457
    first, second = shown["requests"]
    assert first[:2] == ["PUT", "/api/projects/p/types/detection/labels/i1/boxes"]
    assert first[2]["rev"] == 4 and first[2]["boxes"][0]["bbox"] == [0.123457, 0.1, 0.2, 0.2]
    assert second[2]["rev"] == 5 and second[2]["complete"] is True
    assert ["conflict", "i1", 9, 5] in shown["events"]  # with the revision this tab saved last


@needs_node
def test_a_conflict_says_pending_until_it_is_settled():
    shown = node_run(
        MODULE,
        SERVER.replace("onSave: () => undefined", "onSave: (state) => events.push(state)")
        + """
        session.adopt("i1", { rev: 4, complete: false, absent: [], objects: [] });
        conflict = true;
        session.change("i1", { ...session.state("i1"), complete: true });
        await session.flush();
        const during = events.filter((event) => typeof event === "string");
        session.keepTheirs("i1", { rev: 9, boxes: [], shapes: [], complete: false, absent: [] });
        return { during, after: events.filter((event) => typeof event === "string") };
        """,
    )
    assert shown["during"] == ["saving", "pending"]
    assert shown["after"] == ["saving", "pending", "saved"]


@needs_node
def test_the_state_of_an_image_is_the_one_the_server_gives_and_follows_each_saved_write():
    shown = node_run(
        MODULE,
        SERVER.replace(
            "({ rev: body.rev + 1, objects: [] })",
            "({ rev: body.rev + 1, objects: [], status: body.complete ? 'no_object' : 'in_progress' })",
        )
        + """
        session.adopt("i1", { rev: 1, complete: false, absent: [], objects: [], status: "to_label" });
        const read = session.state("i1").status;
        session.change("i1", { ...session.state("i1"), complete: true });
        const before = session.state("i1").status;  // not saved yet: the state the server last gave
        await session.flush();
        return { read, before, after: session.state("i1").status };
        """,
    )
    assert shown == {"read": "to_label", "before": "to_label", "after": "no_object"}


@needs_node
def test_a_write_that_finds_the_image_gone_forgets_it_and_says_saved_not_error():
    shown = node_run(
        MODULE,
        """
const saves = [];
const gone = [];
globalThis.fetch = async () => ({ ok: false, status: 404, json: async () => ({ code: "image_not_found", params: {} }), headers: new Headers() });
const session = mod.createBoxSession({
  projectId: "p", type: "segmentation", shapes: true, delay: 1e9, onSave: (state) => saves.push(state),
  onSaved: () => undefined, onConflict: () => undefined, onGone: (imageId, error) => gone.push([imageId, error.code]),
});
session.adopt("i1", { rev: 1, complete: false, absent: [], objects: [] });
session.change("i1", { ...session.state("i1"), complete: true });
await session.flush();
return { saves, gone, state: session.state("i1"), pending: session.pending() };
        """,
    )
    assert shown["saves"] == ["saving", "saved"]
    assert shown["gone"] == [["i1", "image_not_found"]]
    assert shown["state"] is None and shown["pending"] is False


@needs_node
def test_a_segmentation_session_writes_its_shapes_to_their_own_address():
    shown = node_run(
        MODULE,
        SERVER.replace('type: "detection",', 'type: "segmentation", shapes: true,')
        + """
        session.adopt("i1", { rev: 1, complete: false, absent: [], objects: [] });
        session.change("i1", { ...session.state("i1"), complete: true });
        await session.flush();
        return requests.map(([method, url, body]) => [method, url, Object.keys(body)]);
        """,
    )
    assert shown == [
        [
            "PUT",
            "/api/projects/p/types/segmentation/labels/i1/shapes",
            ["rev", "complete", "absent", "shapes"],
        ]
    ]


@needs_node
def test_a_segmentation_session_reads_and_writes_polygons_and_keeps_masks_untouched():
    out = (
        '{rev: 3, complete: false, absent: [], objects: [{id: "o1", kind: "polygon", class: "c1",'
        ' points: [[0.1, 0.2], [0.4, 0.2], [0.3, 0.6]], holes: [], source: "human", occluded: true},'
        ' {id: "o2", kind: "mask", class: "c2", bbox: [0.5, 0.1, 0.2, 0.3], area: 0.03, png: "masks/x.png"},'
        ' {id: "o3", kind: "box", class: "c1", bbox: [0, 0, 0.1, 0.1]}]}'
    )
    expression = (
        f"[stateFrom({out}, true).boxes.map((item) => [item.id, item.kind, item.class_id,"
        " item.bbox.map((v) => Math.round(v * 10) / 10)]),"
        f" stateFrom({out}).boxes.map((item) => item.id),"
        f" stateFrom({out}, true).boxes.map(shapeBody),"
        " rounded({boxes: [{kind: 'polygon', points: [[0.1234567, 0.5]],"
        " holes: [[[0.3333333, 0.1]]]}]}).boxes[0].points[0][0]]"
    )
    shown = node_json(MODULE, "stateFrom, shapeBody, rounded", expression)
    assert shown[0] == [
        ["o1", "polygon", "c1", [0.1, 0.2, 0.3, 0.4]],
        ["o2", "mask", "c2", [0.5, 0.1, 0.2, 0.3]],
    ]
    assert shown[1] == ["o3"]  # a type of boxes reads only boxes
    assert shown[2] == [
        {
            "id": "o1",
            "class_id": "c1",
            "kind": "polygon",
            "source": "human",
            "track": 0,  # no track: 0 takes one away, as for a box
            "interpolated": False,
            "occluded": True,  # a flag the person set is sent, the two that are off are sent as off
            "truncated": False,
            "difficult": False,
            "points": [[0.1, 0.2], [0.4, 0.2], [0.3, 0.6]],
            "holes": [],
        },
        {
            "id": "o2",
            "class_id": "c2",
            "kind": "mask",
            "source": "human",
            "track": 0,
            "interpolated": False,
        },  # no pixels: the stored mask stays
    ]
    assert shown[3] == 0.123457


@needs_node
def test_after_keep_both_an_undo_takes_back_only_what_this_tab_did():
    script = """
    const none = () => undefined;
    const session = mod.createBoxSession({
      projectId: "p", type: "detection", onSave: none, onSaved: none, onConflict: none, delay: 1e9,
    });
    const box = (id, cls) => ({ id, kind: "box", class: cls, bbox: [0.1, 0.1, 0.2, 0.2] });
    session.adopt("i1", { rev: 2, complete: false, absent: [], objects: [box("o1", "bowl"), box("o2", "broccoli")] });
    const base = session.state("i1");
    session.change("i1", { ...base, boxes: [base.boxes[1]] });  // this tab removes the bowl
    const mine = session.state("i1");
    const theirs = { ...base, rev: 3, boxes: [base.boxes[0], { ...base.boxes[1], class_id: "giraffe" }] };
    session.keepBoth("i1", theirs, mine, base);
    const kept = session.state("i1").boxes.map((item) => item.class_id);
    const undone = session.undo("i1").boxes.map((item) => item.class_id);
    return { kept, undone, rev: session.state("i1").rev };
    """
    assert node_run(MODULE, script) == {"kept": ["giraffe"], "undone": ["bowl", "giraffe"], "rev": 3}


@needs_node
def test_a_staged_copy_is_never_written_and_one_undo_takes_all_of_it_back():
    script = """
    const none = () => undefined;
    const session = mod.createBoxSession({
      projectId: "p", type: "detection", onSave: none, onSaved: none, onConflict: none, delay: 1e9,
    });
    const box = { id: "o1", kind: "box", class: "c1", bbox: [0.1, 0.1, 0.2, 0.2] };
    session.adopt("i1", { rev: 1, complete: false, absent: [], objects: [box] });
    const base = session.state("i1");
    const made = (id, at) => ({ id, class_id: "c1", bbox: [at, at, 0.2, 0.2], source: "human" });
    const copy = { ...base, boxes: [...base.boxes, made("o2", 0.3), made("o3", 0.5)] };
    const out = {};
    out.staged = session.stage("i1", copy);
    out.again = session.stage("i1", copy);
    out.isStaged = session.isStaged("i1");
    out.pending = session.pending();  // no timer, no write
    out.onScreen = session.state("i1").boxes.length;
    out.canUndo = session.canUndo("i1");
    out.discarded = session.discard("i1").boxes.length;  // one step takes the two boxes
    out.after = [session.isStaged("i1"), session.canUndo("i1"), session.pending(), session.discard("i1")];
    session.stage("i1", copy);
    const moved = copy.boxes.map((item) => (item.id === "o2" ? made("o2", 0.31) : item));
    session.change("i1", { ...copy, boxes: moved });
    out.edited = [session.isStaged("i1"), session.pending()];  // an edit lets the whole copy be saved
    session.stage("i1", copy);
    return out;
    """
    shown = node_run(MODULE, script)
    assert shown == {
        "staged": True,
        "again": False,
        "isStaged": True,
        "pending": False,
        "onScreen": 3,
        "canUndo": True,
        "discarded": 1,
        "after": [False, False, False, None],
        "edited": [False, True],
    }


@needs_node
def test_the_write_of_the_session_skips_an_image_whose_copy_waits():
    shown = node_run(
        MODULE,
        SERVER
        + """
        session.adopt("i1", { rev: 1, complete: false, absent: [], objects: [] });
        session.change("i1", { ...session.state("i1"), complete: true });
        session.stage("i1", { ...session.state("i1"), absent: ["c1"] });
        await session.flush();
        const whileHeld = requests.length;
        session.keep("i1");
        await session.flush();
        return { whileHeld, sent: requests.map((item) => item[2].absent) };
        """,
    )
    assert shown == {"whileHeld": 0, "sent": [["c1"]]}


@needs_node
def test_presses_of_the_arrow_keys_on_the_same_objects_are_one_undo_step():
    script = """
    const none = () => undefined;
    const session = mod.createBoxSession({
      projectId: "p", type: "detection", onSave: none, onSaved: none, onConflict: none, delay: 1e9,
    });
    const box = { id: "o1", kind: "box", class: "c1", bbox: [0.1, 0.1, 0.2, 0.2] };
    session.adopt("i1", { rev: 1, complete: false, absent: [], objects: [box] });
    const base = session.state("i1");
    const at = (x) => ({ ...base, boxes: [{ ...base.boxes[0], bbox: [x, 0.1, 0.2, 0.2] }] });
    const x = () => session.state("i1").boxes[0].bbox[0];
    const out = {};
    session.change("i1", at(0.11), "move:o1");
    session.change("i1", at(0.12), "move:o1");
    session.change("i1", at(0.13), "move:o1");
    session.undo("i1");  // the three presses come back as one
    out.joined = [x(), session.canUndo("i1")];
    session.redo("i1");
    session.change("i1", at(0.14), "move:o2");  // another object starts a step of its own
    session.change("i1", at(0.15), null);  // so does a change that is not a key press
    session.undo("i1");
    out.apart = x();
    return out;
    """
    assert node_run(MODULE, script) == {"joined": [0.1, False], "apart": 0.14}


@needs_node
def test_try_again_saves_an_image_whose_write_failed_and_a_conflict_without_the_label_reads_it():
    shown = node_run(
        MODULE,
        SERVER.replace(
            "if (conflict) {",
            """if (init.method === "GET") return { ok: true, status: 200, json: async () => ({ rev: 9, objects: [] }), headers: new Headers() };
  if (failing) return { ok: false, status: 500, json: async () => ({ code: "internal", params: {} }), headers: new Headers() };
  if (bare) return { ok: false, status: 409, json: async () => ({ code: "label_conflict", params: {} }), headers: new Headers() };
  if (conflict) {""",
        )
        .replace("let conflict = false;", "let conflict = false, failing = true, bare = false;")
        .replace(
            "const body = JSON.parse(init.body);", "const body = init.body ? JSON.parse(init.body) : {};"
        )
        + """
        session.adopt("i1", { rev: 4, complete: false, absent: [], objects: [] });
        session.change("i1", { ...session.state("i1"), complete: true });
        await session.flush();
        failing = false;
        await session.flush();  // Try again
        bare = true;
        session.change("i1", { ...session.state("i1"), complete: false });
        await session.flush();
        return { puts: requests.filter((r) => r[0] === "PUT").length, events };
        """,
    )
    assert shown["puts"] == 3
    assert ["saved", "i1", 5] in shown["events"]
    assert ["conflict", "i1", 9, 5] in shown["events"]  # with the revision this tab saved last


@needs_node
def test_a_box_keeps_its_track_and_mark_and_forget_drops_the_other_images_that_wait_for_nothing():
    shown = node_run(
        MODULE,
        SERVER
        + """
        const box = { id: "o1", kind: "box", class: "c1", bbox: [0.1, 0.1, 0.2, 0.2], track: 3, interpolated: true };
        session.adopt("i1", { rev: 1, complete: false, absent: [], objects: [box] });
        session.adopt("i2", { rev: 1, complete: false, absent: [], objects: [{ ...box, track: undefined, interpolated: undefined }] });
        const read = session.state("i1").boxes[0];
        session.change("i1", { ...session.state("i1"), complete: true });
        await session.flush();
        session.adopt("i3", { rev: 1, complete: false, absent: [], objects: [] });
        session.change("i3", { ...session.state("i3"), complete: true });  // waits to be written
        session.forget("i1");
        return { read, sent: requests[0][2].boxes[0], kept: ["i1", "i2", "i3"].map((id) => session.state(id) !== null) };
        """,
    )
    assert shown["read"]["track"] == 3 and shown["read"]["interpolated"] is True
    assert shown["sent"]["track"] == 3 and shown["sent"]["interpolated"] is True
    assert shown["kept"] == [True, False, True]  # the image on screen and one with a write waiting stay


@needs_node
def test_a_label_that_holds_what_the_image_shows_keeps_its_history_and_takes_its_revision():
    shown = node_run(
        MODULE,
        SERVER
        + """
        const box = { id: "o1", kind: "box", class: "c1", bbox: [0.1, 0.1, 0.2, 0.2] };
        session.adopt("i1", { rev: 4, complete: false, absent: [], objects: [box] });
        session.change("i1", { ...session.state("i1"), complete: true });
        await session.flush();
        session.adopt("i1", { rev: 7, complete: true, absent: [], objects: [box] });
        const same = [session.canUndo("i1"), session.state("i1").rev];
        session.adopt("i1", { rev: 8, complete: true, absent: [], objects: [] });
        return { same, other: [session.canUndo("i1"), session.state("i1").boxes.length] };
        """,
    )
    assert shown["same"] == [True, 7]  # the undo stays, the next write sends the new revision
    assert shown["other"] == [False, 0]  # a label that differs starts the history again
