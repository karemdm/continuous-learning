from tests.continuous_learning.web.page_helpers import needs_node, node_run

MODULE = ("shell", "key-catalog.js")


@needs_node
def test_a_catalogued_shortcut_gives_its_id_keys_and_label_to_spread():
    seen = node_run(
        MODULE,
        """
return { copy: mod.keysOf("label.copy_previous"), some: mod.keysOf("label.copy_some"),
  tracks: ["label.track_new", "label.track_fill", "label.follow_back", "label.follow_ahead"]
    .map((id) => mod.keysOf(id).label),
  clash: mod.LABEL_KEYS.filter((item) => item.shift)
    .map((item) => mod.findPageKey(item.codes[0], true, false, false)) };
""",
    )
    assert seen["copy"] == {
        "id": "label.copy_previous",
        "codes": ["KeyD"],
        "shift": True,
        "label": "Shift + D",
    }
    assert seen["some"]["codes"] == ["KeyS"]
    assert seen["tracks"] == ["Shift + O", "Shift + I", "Shift + K", "Shift + L"]
    assert seen["clash"] == [None] * 6  # no key of a Label screen takes them


@needs_node
def test_the_keys_of_the_parts_of_pages_have_one_key_each_in_their_place():
    listed = "return mod.WIDGET_KEYS.map((item) => [item.id, item.scope, item.codes, item.label]);"
    seen = node_run(MODULE, listed)
    by_scope = {}
    for key_id, scope, codes, label in seen:
        assert codes[0].endswith(label) and not key_id.startswith("label.")
        by_scope.setdefault(scope, []).append(codes[0])
    assert sorted(by_scope) == ["batch", "compare", "errors", "map"]
    assert all(len(codes) == len(set(codes)) for codes in by_scope.values())  # no two keys alike in one place
    fit = next(codes for key_id, _, codes, _ in seen if key_id == "map.fit")
    assert fit == ["Digit0", "Numpad0"] and by_scope["batch"] == ["Digit1", "Digit2"]


@needs_node
def test_a_physical_key_is_matched_by_code_and_shift():
    seen = node_run(
        MODULE,
        """
const press = (code, shiftKey = false, key = "") => ({ code, shiftKey, key });
return {
  fit: mod.keyIs("label.fit", press("Digit0")),
  numpad: mod.keyIs("label.fit", press("Numpad0")),
  fitShift: mod.keyIs("label.fit", press("Digit0", true)),
  newer: mod.keyIs("label.newer", press("KeyN", true)),
  newerPlain: mod.keyIs("label.newer", press("KeyN")),
  otherKey: mod.keyIs("label.fit", press("Digit1")),
  digit: mod.keyIs("label.pick", press("Numpad7")),
};
""",
    )
    assert seen == {
        "fit": True,
        "numpad": True,
        "fitShift": False,
        "newer": True,
        "newerPlain": False,
        "otherKey": False,
        "digit": True,
    }


@needs_node
def test_a_key_with_characters_is_matched_by_the_typed_character_on_any_layout():
    seen = node_run(
        MODULE,
        """
const press = (key, shiftKey, code = "Unidentified") => ({ key, shiftKey, code });
return {
  plus: mod.keyIs("label.zoom_in", press("+", true)),
  equals: mod.keyIs("label.zoom_in", press("=", false)),
  wrong: mod.keyIs("label.zoom_in", press("-", false)),
  byCode: mod.keyIs("label.zoom_in", press("a", false, "Equal")),
  slash: mod.keyIs("label.search", press("/", false, "Slash")),
  slashShifted: mod.keyIs("label.search", press("/", true)),
  // a Brazilian keyboard types `[` on the key of the US `]`, and `]` on the key of the US `\\`
  fewer: mod.keyIs("box.threshold_less", press("[", false, "BracketRight")),
  more: mod.keyIs("box.threshold_more", press("]", false, "Backslash")),
  notFewer: mod.keyIs("box.threshold_less", press("]", false, "BracketLeft")),
};
""",
    )
    assert seen == {
        "plus": True,
        "equals": True,
        "wrong": False,
        "byCode": False,
        "slash": True,
        "slashShifted": False,
        "fewer": True,
        "more": True,
        "notFewer": False,
    }


@needs_node
def test_an_unknown_key_name_is_an_error_not_a_silent_miss():
    seen = node_run(
        MODULE,
        """
try {
  mod.keyIs("label.nothing", { code: "KeyA", shiftKey: false, key: "a" });
} catch (error) {
  return error.message;
}
return null;
""",
    )
    assert seen == "unknown page key label.nothing"


@needs_node
def test_pagekey_and_keymatch_build_a_match_function_with_the_label_and_the_state():
    seen = node_run(
        MODULE,
        """
const undo = mod.pageKey("label.undo");
const gated = mod.keyMatch("label.clear", (event) => event.armed === true);
const z = { code: "KeyZ", shiftKey: false, key: "z" };
const del = { code: "Delete", shiftKey: false, key: "Delete" };
return {
  undo: [undo.match(z), undo.mod, undo.label],
  gated: [gated.match(del), gated.match({ ...del, armed: true }), gated.match({ ...z, armed: true })],
};
""",
    )
    assert seen["undo"] == [True, True, "Ctrl / ⌘ + Z"]
    assert seen["gated"] == [False, True, False]


@needs_node
def test_a_clash_names_every_fixed_key_that_has_the_key():
    seen = node_run(
        MODULE,
        """
return {
  digit: mod.findPageKey("Digit1", false, false),
  undo: mod.findPageKey("KeyZ", false, true),
  free: mod.findPageKey("KeyQ", false, true),
};
""",
    )
    assert seen["digit"]["ids"] == ["label.pick", "box.class"]
    assert seen["digit"]["id"] == "label.pick"
    assert seen["digit"]["title"] == "ui.label.keys.pick / ui.boxes.keys.class"
    assert seen["undo"]["ids"] == ["label.undo", "box.undo_stroke"]
    assert seen["free"] is None


@needs_node
def test_a_letter_clashes_with_the_class_search_only_as_a_single_key():
    seen = node_run(
        MODULE,
        """
const single = mod.findPageKey("KeyQ", false, false, true);
const shifted = mod.findPageKey("KeyQ", true, false, true);
const sequence = mod.findPageKey("KeyQ", false, false, false);
return { single: single?.ids ?? null, shifted: shifted?.ids ?? null, sequence };
""",
    )
    assert seen == {"single": ["label.type"], "shifted": ["label.type"], "sequence": None}


@needs_node
def test_the_caps_of_the_keys_no_page_remaps_are_written_once():
    caps = node_run(MODULE, "return mod.KEY_CAPS;")
    assert caps == {"enter": "Enter", "tab": "Tab", "escape": "Esc", "complete": "Ctrl / ⌘ + Enter"}
