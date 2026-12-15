from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_data_page


@needs_node
def test_the_tab_of_data_is_remembered_per_project():
    keys = node_json(("components", "data", "data-state.js"), "tabKey", '[tabKey("p0001"), tabKey("p0002")]')
    assert keys == ["data_tab_p0001", "data_tab_p0002"]


def test_no_part_of_the_app_writes_the_tab_of_data_under_one_key_for_every_project():
    assert "writeSetting(TAB_KEY" not in read_data_page() and "readSetting(TAB_KEY" not in read_data_page()
