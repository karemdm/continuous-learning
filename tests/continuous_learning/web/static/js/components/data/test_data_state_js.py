from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_data_page

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_tab_of_data_is_remembered_per_project():
    keys = node_json(("components", "data", "data-state.js"), "tabKey", '[tabKey("p0001"), tabKey("p0002")]')
    assert keys == ["data_tab_p0001", "data_tab_p0002"]


def test_no_part_of_the_app_writes_the_tab_of_data_under_one_key_for_every_project():
    assert "writeSetting(TAB_KEY" not in read_data_page() and "readSetting(TAB_KEY" not in read_data_page()


@needs_node
def test_the_address_names_the_tab_of_data_and_wins_over_the_remembered_one():
    tabs = node_json(
        ("components", "data", "data-state.js"),
        "tabFromRoute",
        '[tabFromRoute("#/p/p0001/data?tab=curation", "tasks"), tabFromRoute("#/p/p0001/data", "tasks"),'
        ' tabFromRoute("#/p/p0001/data?tab=nope", ""), tabFromRoute("#/p/p0001/data", "")]',
    )
    assert tabs == ["curation", "tasks", "images", "images"]


@needs_node
def test_the_open_tab_is_written_in_the_address_and_images_leaves_it_out():
    hashes = node_json(
        ("components", "data", "data-state.js"),
        "routeWithTab",
        '[routeWithTab("#/p/p0001/data?segment=review", "curation"),'
        ' routeWithTab("#/p/p0001/data?tab=tasks", "images")]',
    )
    assert (
        hashes[0].startswith("#/p/p0001/data?")
        and "tab=curation" in hashes[0]
        and "segment=review" in hashes[0]
    )
    assert hashes[1] == "#/p/p0001/data"


def test_data_shows_images_then_curation_then_tasks():
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert (
        page.index('id="data-tab-images"')
        < page.index('id="data-tab-curation"')
        < page.index('id="data-tab-tasks"')
    )
