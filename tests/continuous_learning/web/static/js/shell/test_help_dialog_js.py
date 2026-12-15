from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_help_names_the_screen_of_each_address():
    routes = (
        '[{kind: "projects"}, {kind: "settings"}, {kind: "not-found"},'
        ' {kind: "project", section: "label"}, {kind: "project", section: "settings"}]'
    )
    screens = node_json(("shell", "help-dialog.js"), "helpScreen", f"{routes}.map(helpScreen)")
    assert screens == ["projects", "app_settings", "projects", "label", "settings"]
