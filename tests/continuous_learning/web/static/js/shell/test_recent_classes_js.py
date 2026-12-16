from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "recent-classes.js")

BLOCKED = """
const blocked = () => { throw new Error("storage blocked"); };
Object.defineProperty(globalThis, "localStorage", {
  configurable: true, value: { getItem: blocked, setItem: blocked },
});
"""


@needs_node
def test_nothing_saved_gives_an_empty_list():
    seen = dom_run(MODULE, 'return mod.readRecent("p1");')
    assert seen == []


@needs_node
def test_the_class_used_last_goes_first_and_is_not_listed_twice():
    seen = dom_run(
        MODULE,
        """
mod.pushRecent("p1", "a");
mod.pushRecent("p1", "b");
const third = mod.pushRecent("p1", "c");
const again = mod.pushRecent("p1", "a");
return { third, again, read: mod.readRecent("p1"), raw: localStorage.getItem("cl.recent_p1") };
""",
    )
    assert seen["third"] == ["c", "b", "a"]
    assert seen["again"] == ["a", "c", "b"]
    assert seen["read"] == ["a", "c", "b"]
    assert seen["raw"] == '["a","c","b"]'


@needs_node
def test_only_the_last_nine_are_kept_and_each_project_has_its_own_list():
    seen = dom_run(
        MODULE,
        """
for (let i = 1; i <= 12; i++) { mod.pushRecent("p1", `c${i}`); }
mod.pushRecent("p2", "x");
return { max: mod.RECENT_MAX, p1: mod.readRecent("p1"), p2: mod.readRecent("p2") };
""",
    )
    assert seen["max"] == 9
    assert seen["p1"] == ["c12", "c11", "c10", "c9", "c8", "c7", "c6", "c5", "c4"]
    assert seen["p2"] == ["x"]


@needs_node
def test_a_damaged_saved_value_is_read_as_empty_or_cleaned():
    seen = dom_run(
        MODULE,
        """
localStorage.setItem("cl.recent_p1", "{not json");
const broken = mod.readRecent("p1");
localStorage.setItem("cl.recent_p1", '{"a":1}');
const notList = mod.readRecent("p1");
localStorage.setItem("cl.recent_p1", '["a", 3, null, "b"]');
const mixed = mod.readRecent("p1");
const pushed = mod.pushRecent("p1", "z");
return { broken, notList, mixed, pushed };
""",
    )
    assert seen == {"broken": [], "notList": [], "mixed": ["a", "b"], "pushed": ["z", "a", "b"]}


@needs_node
def test_blocked_storage_gives_an_empty_list_and_a_push_still_answers():
    seen = dom_run(
        MODULE,
        BLOCKED
        + """
return { read: mod.readRecent("p1"), pushed: mod.pushRecent("p1", "a") };
""",
    )
    assert seen == {"read": [], "pushed": ["a"]}
