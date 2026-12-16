from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-config.js")


@needs_node
def test_the_settings_keys_are_distinct_non_empty_strings():
    keys = dom_run(
        MODULE,
        "return [mod.AUTO_KEY, mod.ORDER_KEY, mod.QUEUE_KEY, mod.TAB_KEY];",
    )

    assert all(isinstance(key, str) and key.strip() == key and key for key in keys)
    assert len(set(keys)) == len(keys)


@needs_node
def test_the_numbers_are_positive_whole_numbers_with_sensible_ranges():
    numbers = dom_run(
        MODULE,
        """
return {
  summary: mod.SUMMARY_DELAY_MS, ahead: mod.PRELOAD_AHEAD, click: mod.CLICK_PX,
  dense: mod.DENSE_FROM, undo: mod.UNDO_TOAST_MS,
};
""",
    )

    assert all(isinstance(value, int) and value > 0 for value in numbers.values())
    assert numbers["summary"] < numbers["undo"]
    assert numbers["click"] < 20
    assert numbers["dense"] >= 2


@needs_node
def test_the_queue_width_query_is_a_usable_media_query():
    answer = dom_run(
        MODULE,
        """
const seen = [];
globalThis.matchMedia = (query) => { seen.push(query); return { matches: true, media: query }; };
const result = matchMedia(mod.QUEUE_OPEN_FROM);
return { query: seen[0], matches: result.matches, same: seen[0] === mod.QUEUE_OPEN_FROM };
""",
    )

    assert answer["same"] and answer["matches"]
    assert answer["query"].startswith("(min-width:") and answer["query"].endswith("px)")


@needs_node
def test_the_settings_keys_can_be_kept_and_read_back_from_local_storage():
    stored = dom_run(
        MODULE,
        """
for (const key of [mod.AUTO_KEY, mod.QUEUE_KEY, mod.TAB_KEY]) localStorage.setItem(key, key + "!");
return [mod.AUTO_KEY, mod.QUEUE_KEY, mod.TAB_KEY].map((key) => localStorage.getItem(key));
""",
    )

    assert stored == ["label_auto_advance!", "label_queue!", "label_tab!"]
