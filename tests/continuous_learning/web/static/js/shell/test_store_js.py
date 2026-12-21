from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "store.js")

BLOCKED = """
const blocked = () => { throw new Error("storage blocked"); };
Object.defineProperty(globalThis, "localStorage", {
  configurable: true, value: { getItem: blocked, setItem: blocked },
});
"""


@needs_node
def test_a_saved_setting_is_read_back_under_the_prefix():
    seen = dom_run(
        MODULE,
        """
const saved = mod.writeSetting("lang", "pt");
return { saved, read: mod.readSetting("lang"), raw: localStorage.getItem("cl.lang") };
""",
    )
    assert seen == {"saved": True, "read": "pt", "raw": "pt"}


@needs_node
def test_a_missing_setting_gives_the_fallback_or_null():
    seen = dom_run(
        MODULE,
        """
return { none: mod.readSetting("nope"), fallback: mod.readSetting("nope", "en") };
""",
    )
    assert seen == {"none": None, "fallback": "en"}


@needs_node
def test_an_empty_text_is_a_saved_value_not_a_missing_one():
    seen = dom_run(
        MODULE,
        """
mod.writeSetting("project", "");
return mod.readSetting("project", "fallback");
""",
    )
    assert seen == ""


@needs_node
def test_other_keys_of_the_page_are_not_read_as_settings():
    seen = dom_run(
        MODULE,
        """
localStorage.setItem("lang", "foreign");
return mod.readSetting("lang", "own");
""",
    )
    assert seen == "own"


@needs_node
def test_blocked_storage_gives_the_fallback_and_a_failed_write_says_so():
    seen = dom_run(
        MODULE,
        BLOCKED
        + """
return { read: mod.readSetting("lang", "en"), write: mod.writeSetting("lang", "pt") };
""",
    )
    assert seen == {"read": "en", "write": False}


@needs_node
def test_missing_storage_does_not_break_the_app_either():
    seen = dom_run(
        MODULE,
        """
Object.defineProperty(globalThis, "localStorage", { configurable: true, value: undefined });
return { read: mod.readSetting("lang", "en"), write: mod.writeSetting("lang", "pt") };
""",
    )
    assert seen == {"read": "en", "write": False}


@needs_node
def test_a_session_value_is_kept_for_the_tab_and_an_empty_one_is_forgotten():
    seen = dom_run(
        MODULE,
        """
const kept = new Map();
globalThis.sessionStorage = {
  getItem: (k) => (kept.has(k) ? kept.get(k) : null),
  setItem: (k, v) => kept.set(k, v),
  removeItem: (k) => kept.delete(k),
};
mod.writeSessionValue("projects_query", "bulk");
const key = "cl.projects_query";
const read = [mod.readSessionValue("projects_query"), kept.get(key), localStorage.getItem(key)];
mod.writeSessionValue("projects_query", "");
return { read, after: [mod.readSessionValue("projects_query", "none"), kept.size] };
""",
    )
    assert seen == {"read": ["bulk", "bulk", None], "after": ["none", 0]}


@needs_node
def test_a_blocked_session_storage_gives_the_fallback_and_never_throws():
    seen = dom_run(
        MODULE,
        """
const blocked = () => { throw new Error("storage blocked"); };
globalThis.sessionStorage = { getItem: blocked, setItem: blocked, removeItem: blocked };
mod.writeSessionValue("projects_query", "bulk");
return mod.readSessionValue("projects_query", "none");
""",
    )
    assert seen == "none"
