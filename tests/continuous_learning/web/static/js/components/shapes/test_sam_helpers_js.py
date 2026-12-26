from tests.continuous_learning.web.page_helpers import SAM_NAMES, needs_node, node_json


@needs_node
def test_click_to_segment_names_the_candidates_and_walks_them():
    expression = (
        "[[0, 1, 2].map((index) => candidateKey(index, 3)), candidateKey(0, 1),"
        " stepCandidate(2, 1, 3), stepCandidate(0, -1, 3), stepCandidate(0, 1, 0)]"
    )
    shown = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert shown == [
        ["ui.sam.candidate.part", "ui.sam.candidate.piece", "ui.sam.candidate.whole"],
        "ui.sam.candidate.single",
        0,
        2,
        0,
    ]


@needs_node
def test_each_of_three_candidates_has_a_tooltip_that_says_what_it_covers():
    expression = "[[0, 1, 2].map((index) => candidateHint(index, 3)), candidateHint(0, 2)]"
    shown = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert shown == [
        ["ui.sam.candidate.part_hint", "ui.sam.candidate.piece_hint", "ui.sam.candidate.whole_hint"],
        "ui.sam.candidate.single_hint",
    ]


@needs_node
def test_click_to_segment_tells_a_click_from_a_box_and_writes_the_prompts():
    expression = (
        "[isDrag([0, 0], [3, 2]), isDrag([0, 0], [4, 3]), relativeBox([0.8, -0.2], [0.2, 0.5]),"
        " decodeBody('i1', [{point: [0.1, 0.2], positive: true},"
        " {point: [0.3, 0.4], positive: false}], null),"
        " decodeBody('i1', [], [0, 0, 1, 1], 'mobilesam')]"
    )
    shown = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert shown == [
        False,
        True,
        [0.2, 0, 0.8, 0.5],
        {"image_id": "i1", "component": "sam21", "points": [[0.1, 0.2, 1], [0.3, 0.4, 0]]},
        {"image_id": "i1", "component": "mobilesam", "points": [], "box": [0, 0, 1, 1]},
    ]


@needs_node
def test_click_to_segment_says_about_n_seconds_only_when_measured_and_warns_on_a_wide_mask():
    expression = "[preparingText(null), preparingText(0), preparingText(7.6).key, isWide(0.81), isWide(0.8)]"
    shown = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert shown[0] == {"key": "ui.sam.preparing.unknown", "params": {}} and shown[1] == shown[0]
    assert shown[2:] == ["ui.sam.preparing.about", True, False]


@needs_node
def test_the_pill_says_how_many_jobs_the_image_waits_for_before_its_time():
    expression = "[preparingText(7.6, 2), preparingText(7.6, 0).key]"
    waiting, alone = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert waiting == {"key": "ui.sam.preparing.waiting", "params": {"count": 2}}
    assert alone == "ui.sam.preparing.about"


@needs_node
def test_click_to_segment_keeps_a_candidate_as_polygons_with_their_own_ids_and_outline():
    expression = (
        "(() => { const part = { points: [[0, 0], [1, 0], [1, 1], [0, 1]], holes: [],"
        " outline: [[[0, 0], [0.5, 0.001], [1, 0], [1, 1], [0, 1]]], tolerance: 1.5 };"
        " const made = polygonsOf([part, part], 'c001', idsFrom('o3', 2));"
        " return [idsFrom('o3', 3), idsFrom('o1', 0), made.map((item) => [item.id, item.kind, item.class_id,"
        " item.source, item.points.length, item.outline[0].length, item.tolerance])]; })()"
    )
    names = SAM_NAMES + ", idsFrom, polygonsOf"
    shown = node_json(("components", "shapes", "sam-helpers.js"), names, expression)
    assert shown[:2] == [["o3", "o4", "o5"], []]
    assert shown[2] == [
        ["o3", "polygon", "c001", "human", 4, 5, 1.5],
        ["o4", "polygon", "c001", "human", 4, 5, 1.5],
    ]


@needs_node
def test_the_candidate_list_goes_right_then_left_then_below_then_above_the_object_and_else_to_the_corner():
    expression = (
        "[[{left: 100, top: 100, right: 200, bottom: 200}, {width: 800, height: 600}],"
        " [{left: 600, top: 100, right: 750, bottom: 200}, {width: 800, height: 600}],"
        " [{left: 50, top: 50, right: 750, bottom: 300}, {width: 800, height: 600}],"
        " [{left: 50, top: 300, right: 750, bottom: 590}, {width: 800, height: 600}],"
        " [{left: 0, top: 0, right: 800, bottom: 600}, {width: 800, height: 600}],"
        " [{left: 100, top: 0, right: 200, bottom: 30}, {width: 800, height: 600}]]"
        ".map(([mark, outer]) => placeBeside([mark], {width: 120, height: 100}, outer))"
    )
    shown = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert shown == [
        {"left": 208, "top": 100},
        {"left": 472, "top": 100},
        {"left": 340, "top": 308},
        {"left": 340, "top": 192},
        {"left": 672, "top": 492},
        {"left": 208, "top": 8},
    ]


@needs_node
def test_a_mask_that_fills_the_frame_puts_the_candidate_list_beside_the_points_or_far_from_them():
    # the list went to the bottom-right corner, over the point that was just clicked there
    expression = (
        "[[{left: 0, top: 0, right: 800, bottom: 600}, {left: 600, top: 400, right: 610, bottom: 410}]]"
        ".flatMap((marks) => [placeBeside(marks, {width: 500, height: 400}, {width: 800, height: 600}),"
        " placeBeside(marks, {width: 700, height: 500}, {width: 800, height: 600})])"
    )
    shown = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert shown == [{"left": 92, "top": 192}, {"left": 8, "top": 8}]
