from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "place-memory.js")


@needs_node
def test_a_place_is_taken_once_and_only_for_its_project():
    shown = dom_run(
        MODULE,
        """
        const memory = mod.placeMemory();
        const none = memory.take("p1");
        memory.keep({ projectId: "p1", index: 4 });
        const other = memory.take("p2");  // another project does not get it, and it is forgotten
        memory.keep({ projectId: "p1", index: 5 });
        return { none, other, place: memory.take("p1"), again: memory.take("p1") };
        """,
    )
    assert shown == {"none": None, "other": None, "place": {"projectId": "p1", "index": 5}, "again": None}
