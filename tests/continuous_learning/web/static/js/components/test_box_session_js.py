from tests.continuous_learning.web.page_helpers import needs_node, node_json, node_run, read_static


def test_the_box_session_saves_the_whole_image_with_its_revision():
    session = read_static("js", "components", "box-session.js")
    assert '`${s.base}/labels/${imageId}/${s.shapes ? "shapes" : "boxes"}`' in session
    assert 'method: "PUT"' in session
    assert "rev: saved.rev" in session and 'error.code === "label_conflict"' in session
    assert "const DIGITS = 1e6;" in session  # the server rounds to 1e-6: the screen keeps the same values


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
    shown = node_json(("components", "box-session.js"), "stateFrom, shapeBody, rounded", expression)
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
            "occluded": True,  # a flag the person set is sent, the two that are off are sent as off
            "truncated": False,
            "difficult": False,
            "points": [[0.1, 0.2], [0.4, 0.2], [0.3, 0.6]],
            "holes": [],
        },
        {"id": "o2", "class_id": "c2", "kind": "mask", "source": "human"},  # no pixels: the stored mask stays
    ]
    assert shown[3] == 0.123457
    session = read_static("js", "components", "box-session.js")
    assert '`${s.base}/labels/${imageId}/${s.shapes ? "shapes" : "boxes"}`' in session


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
    shown = node_run(("components", "box-session.js"), script)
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


def test_the_write_of_the_session_skips_an_image_whose_copy_waits():
    session = read_static("js", "components", "box-session.js")
    assert "if (item.held) {\n    return;" in session.replace("\r\n", "\n")
    assert "item.held = false;" in session
    assert "stage: (imageId, next) => stage(s, imageId, next)" in session
