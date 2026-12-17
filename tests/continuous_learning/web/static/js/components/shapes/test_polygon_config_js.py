from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node


def read_config() -> dict:
    return dom_run(
        ("components", "shapes", "polygon-config.js"),
        "return { ...mod, media: matchMedia(mod.COARSE).media };",
    )


@needs_node
def test_the_reach_of_a_vertex_is_wider_than_the_edge_and_snap_reaches_and_the_border_zone():
    config = read_config()
    reaches = [
        config["VERTEX_REACH_PX"],
        config["EDGE_REACH_PX"],
        config["SNAP_PX"],
        config["BORDER_PX"],
    ]
    assert reaches == sorted(reaches, reverse=True)
    assert all(value > 0 for value in reaches)


@needs_node
def test_the_opacities_are_shares_and_a_dimmed_outline_stays_fainter_than_one_at_rest():
    config = read_config()
    for name in ("HOVER_BOOST", "SELECT_BOOST", "DIM", "EDGE_ALPHA", "EDGE_DIM", "NEW_SHARE"):
        assert 0 < config[name] < 1, name
    assert config["EDGE_DIM"] < config["EDGE_ALPHA"] < 1
    assert config["HOVER_BOOST"] < config["SELECT_BOOST"]
    assert config["DIM"] == config["EDGE_DIM"]


@needs_node
def test_the_double_click_window_and_the_message_time_are_positive_and_the_message_outlasts_it():
    config = read_config()
    assert 0 < config["DOUBLE_MS"] < config["MESSAGE_MS"]
    assert config["DOUBLE_PX"] > 0
    assert config["DUPLICATE_SHIFT"] > 0


@needs_node
def test_the_chip_room_fits_a_chip_and_the_ring_room_is_smaller_than_the_chip_room():
    config = read_config()
    assert config["CHIP_MIN_WIDTH"] > config["CHIP_MIN_HEIGHT"] > 0
    assert 0 < config["RING_ROOM"] < config["CHIP_ROOM"] <= config["CHIP_MIN_HEIGHT"]


@needs_node
def test_the_touch_query_is_one_media_query_that_names_a_coarse_pointer_and_a_phone_width():
    config = read_config()
    assert config["media"] == config["COARSE"]
    parts = [part.strip() for part in config["COARSE"].split(",")]
    assert len(parts) == 2 and all(part.startswith("(") and part.endswith(")") for part in parts)
