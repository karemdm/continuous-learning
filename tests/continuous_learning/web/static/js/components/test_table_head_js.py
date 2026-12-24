from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "table-head.js")


@needs_node
def test_a_column_without_a_visible_title_is_named_for_assistive_technology():
    script = """
    const note = mod.hiddenHead();
    const bar = mod.hiddenHead("ui.table.bar");
    return [note.localName, note.getAttribute("scope"), note.textContent, note.firstChild.className,
      bar.textContent];
    """
    found = dom_run(MODULE, script)
    assert found == ["th", "col", "ui.table.note", "sr-only", "ui.table.bar"]
