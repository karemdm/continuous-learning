from tests.continuous_learning.web.page_helpers import needs_node, node_run, read_static

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_copy_comes_from_the_nearest_earlier_image_that_has_boxes_and_is_not_kept_to_measure():
    script = """
    const kept = { id: "b", boxes: 3, reference: { seen: false } };
    const items = [{ id: "a", boxes: 2 }, kept, { id: "c", boxes: 0 }];
    const at = (index) => ({ queue: { index: () => index, itemAt: (i) => items[i] ?? null } });
    const held = (reference) => mod.isHeldImage({ reference });
    return [mod.previousSource(at(3))?.id, mod.previousSource(at(1))?.id, mod.previousSource(at(0)) ?? null,
      held({ seen: false }), held({ seen: true }), held(undefined)];
    """
    assert node_run(("components", "boxes", "box-copy.js"), script) == ["a", "a", None, True, False, False]


@needs_node
def test_with_no_earlier_image_with_boxes_the_copy_comes_from_the_last_image_given_boxes_on_the_screen():
    # in To label and To review the earlier images of the list have no boxes, so the copy was always off
    script = """
    let current = { id: "n", name: "n.jpg" };
    const s = { lastSource: null, queue: { index: () => 1, itemAt: () => ({ id: "x", boxes: 0 }),
      current: () => current } };
    const none = mod.previousSource(s);
    mod.noteSource(s, { id: "d", name: "d.jpg" }, 2);
    const found = mod.previousSource(s);
    current = { id: "d", name: "d.jpg" };
    const self = mod.previousSource(s);
    mod.noteSource(s, { id: "h", name: "h.jpg", reference: { seen: false } }, 4);
    const held = s.lastSource.id;
    mod.noteSource(s, { id: "d", name: "d.jpg" }, 0);
    return [none, found, self, held, s.lastSource];
    """
    assert node_run(("components", "boxes", "box-copy.js"), script) == [
        None,
        {"id": "d", "name": "d.jpg", "boxes": 2},
        None,
        "d",
        None,
    ]


@needs_node
def test_the_control_is_hidden_on_an_image_kept_to_measure_and_off_with_its_reason_otherwise():
    script = """
    const make = ({ shaped = false, image, earlier = [], state = { boxes: [] } }) => ({
      shaped,
      say: (key) => key,
      queue: { current: () => image, index: () => earlier.length, itemAt: (i) => earlier[i] ?? null },
      session: { state: () => state },
    });
    const one = { id: "i", name: "i.jpg" };
    const view = (s) => { const v = mod.copyView(s); return [v.hidden, v.reason]; };
    return [
      view(make({ image: { ...one, reference: { seen: false } }, earlier: [{ boxes: 2 }] })),
      view(make({ shaped: true, image: one, earlier: [{ boxes: 2 }] })),
      view(make({ image: null })),
      view(make({ image: one })),
      view(make({ image: one, earlier: [{ boxes: 0 }] })),
      view(make({ image: one, earlier: [{ boxes: 2 }], state: { boxes: [{ id: "o1" }] } })),
      view(make({ image: one, earlier: [{ boxes: 2 }] })),
    ];
    """
    assert node_run(("components", "boxes", "box-copy.js"), script) == [
        [True, None],  # kept to measure: never offered
        [False, None],  # polygons and masks are copied too
        [True, None],  # no image
        [False, "ui.boxes.copy.none"],
        [False, "ui.boxes.copy.none"],
        [False, "ui.boxes.copy.has_boxes"],
        [False, None],
    ]


def test_the_copy_is_the_persons_never_a_models_and_its_shortcut_is_listed():
    copy = read_static("js", "components", "boxes", "box-copy.js")
    assert 'source: "human"' in copy
    assert "{ ...box," not in copy  # the original's source is never carried over
    catalog = read_static("js", "shell", "key-catalog.js")
    assert (
        'codes: ["KeyD"], shift: true, label: "Shift + D"' in catalog
        and 'keysOf("label.copy_previous")' in copy
    )
    keys = read_static("js", "components", "boxes", "box-shortcuts.js")
    assert "      copyKey(s),\n" in keys.replace("\r\n", "\n")  # boxes and shapes both list it
    assert "s.shaped ? [] : [copyKey(s)]" not in keys
    assert keys.index("copyKey(s)") < keys.index("flagKey(s),")
    assert '"KeyD"' not in keys  # a plain D belongs to no screen of boxes
    info = read_static("js", "components", "label", "label-info.js")
    assert 'row(s, "ui.boxes.copy.info_term", facts.copied);' in info
    strip = read_static("js", "components", "boxes", "box-strip.js")
    assert "copied: copiedText(s, image)," in strip and "paintCopy(s);" in strip


def test_the_copy_works_on_polygons_and_masks_and_filters_by_the_ids_the_person_ticked():
    copy = read_static("js", "components", "boxes", "box-copy.js")
    assert "s.shaped ||" not in copy  # the segmentation types are offered the copy too
    assert "(ids === null || ids.has(item.id))" in copy
    assert "export async function copyPrevious(s, ids = null)" in copy
    editor = read_static("js", "components", "shapes", "polygon-editor.js")
    assert 'import { masksApi } from "./mask-api.js";' in editor
    assert "async readMask(url)" in read_static("js", "components", "shapes", "mask-api.js")


def test_the_label_copy_commands_have_a_key_and_an_id_and_the_palette_has_a_button():
    copy = (STATIC_DIR / "js" / "components" / "boxes" / "box-copy.js").read_text(encoding="utf-8")
    pick = (STATIC_DIR / "js" / "components" / "boxes" / "box-copy-pick.js").read_text(encoding="utf-8")
    assert 'keysOf("label.copy_previous")' in copy and 'keysOf("label.copy_some")' in pick
    shortcuts = (STATIC_DIR / "js" / "components" / "boxes" / "box-shortcuts.js").read_text(encoding="utf-8")
    assert "copyPickKey(s)" in shortcuts
    base = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    assert 'id="palette-button"' in base and "ui.palette.title" in base


def test_a_copy_says_not_saved_until_kept_or_undone_and_drops_the_tooltip_of_the_button():
    copy = read_static("js", "components", "boxes", "box-copy.js")
    staged = copy[copy.index("function stageCopy(") :].split("\n}\n")[0]
    assert 'paintSave(s, "pending");' in staged and "hideTip();" in staged
    for name in ("export function undoCopy(", "export function dropPendingCopies("):
        assert "settlePending(s);" in copy[copy.index(name) :].split("\n}\n")[0]
    settle = copy[copy.index("function settlePending(") :].split("\n}\n")[0]
    assert '=== "pending"' in settle and 'paintSave(s, "saved");' in settle
