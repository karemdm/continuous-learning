from tests.continuous_learning.web.page_helpers import needs_node, node_run

MODULE = ("components", "shapes", "sam-config.js")


@needs_node
def test_a_pointer_past_a_few_pixels_draws_a_box_and_a_mask_over_most_of_the_image_is_wide():
    found = node_run(MODULE, "return [mod.DRAG_PX, mod.WIDE_SHARE, mod.THUMB_PX, mod.PREVIEW_ALPHA];")
    assert found == [4, 0.8, 64, 0.5]


@needs_node
def test_the_timings_let_the_tool_say_it_is_computing_before_it_polls_again():
    found = node_run(MODULE, "return [mod.SLOW_MS, mod.POLL_MS, mod.SLOW_MS < mod.POLL_MS];")
    assert found == [600, 700, True]


@needs_node
def test_the_setting_keys_and_the_default_engine_are_the_ones_the_tool_keeps():
    found = node_run(
        MODULE,
        "return [mod.MODE_KEY, mod.KEEP_KEY, mod.ENGINE_KEY, mod.DEFAULT_ENGINE];",
    )
    assert found == ["sam_mode", "sam_keep", "sam_engine", "sam21"]


@needs_node
def test_three_candidates_are_named_part_piece_and_whole_in_order_of_area():
    found = node_run(MODULE, "return mod.NAMES;")
    assert found == ["ui.sam.candidate.part", "ui.sam.candidate.piece", "ui.sam.candidate.whole"]


@needs_node
def test_a_job_has_ended_in_done_failed_cancelled_or_interrupted_but_not_while_it_waits_or_runs():
    script = (
        "return [[...mod.ENDED].sort(),"
        " ['queued', 'running', 'preparing'].map((state) => mod.ENDED.has(state))];"
    )
    found = node_run(MODULE, script)
    assert found == [["cancelled", "done", "failed", "interrupted"], [False, False, False]]
