# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "label", "label-flags.js")

# a Label screen with two images in its queue, the Info tab and the badge beside the name
SCREEN = """
const sent = [];
globalThis.fetch = async (url, init = {}) => {
  const body = JSON.parse(init.body);
  sent.push([String(url), body]);
  return { ok: true, status: 200, json: async () => ({ ids: body.ids }), headers: new Headers() };
};
const settle = async () => { for (let i = 0; i < 10; i += 1) await tick(); };
const images = [{ id: "a", flag: null }, { id: "b", flag: null }];
const flagged = [];
const tabs = [];
const s = { project: { id: "p1" }, tabs: { show: (tab) => tabs.push(tab) }, onFlagged: (change) => flagged.push(change.kind),
  queue: { itemAt: (i) => images[i] ?? null, current: () => images[0] } };
const badge = document.createElement("span");
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
s.flag = mod.labelFlagSection(s, badge);
document.body.append(s.flag.element);
s.flag.show(images[0]);
"""


@needs_node
def test_flagging_the_image_on_screen_is_a_yes_no_mark_with_no_note_in_the_info_tab():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const before = [badge.hidden, s.flag.element.querySelector("input, textarea")];
        s.flag.element.querySelector(".flag-add").click();
        await settle();
        const state = s.flag.element.querySelector(".lightbox-flag-state").textContent;
        const after = [badge.hidden, badge.querySelector(".label-flag-text").textContent, images[0].flag.note, state];
        s.flag.element.querySelector(".flag-remove").click();
        await settle();
        return { before, after, removed: [badge.hidden, images[0].flag], sent: sent.map(([url, body]) => [url, body.note ?? null]), flagged };
        """,
    )
    assert shown["before"] == [True, None]
    assert shown["after"] == [False, "ui.flags.badge", "", "ui.flags.flagged_at"]
    assert shown["removed"] == [True, None] and shown["flagged"] == ["add", "remove"]
    assert shown["sent"] == [
        ["/api/projects/p1/flags/add", ""],
        ["/api/projects/p1/flags/remove", None],
    ]


@needs_node
def test_shift_m_flags_the_image_at_once_says_so_and_flags_off_on_the_second_press():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const key = mod.flagKey(s);
        const press = (shiftKey) => key.match({ code: "KeyM", key: shiftKey ? "M" : "m", shiftKey });
        const matches = [press(true), press(false)];
        key.handler();
        await settle();
        const toast = () => region.textContent;
        const now = [images[0].flag !== null, toast()];
        key.handler();
        await settle();
        return { matches, tabs, now, off: images[0].flag, sent: sent.map(([url]) => url), toast: toast() };
        """,
    )
    assert shown["matches"] == [True, False] and shown["tabs"] == []
    assert shown["now"][0] is True and "ui.flags.toast_flagged" in shown["now"][1]
    assert shown["off"] is None and "ui.flags.toast_unflagged" in shown["toast"]
    assert shown["sent"] == ["/api/projects/p1/flags/add", "/api/projects/p1/flags/remove"]


@needs_node
def test_a_flag_that_check_labels_takes_as_an_answer_leaves_the_message_to_the_walk():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.flagChecks = () => true;
        await mod.toggleFlag(s);
        await settle();
        return { flag: images[0].flag !== null, toast: region.textContent, flagged };
        """,
    )
    assert shown == {"flag": True, "toast": "", "flagged": ["add"]}


def test_both_label_screens_have_the_flag_badge_and_shift_m():
    # the wiring of the whole Label screens, their page and their style sheet: no runtime equivalent in Node
    for module, badge in (
        (("label", "label-init.js"), 'labelFlagSection(s, q(s, "#label-flag-badge"))'),
        (("boxes", "box-build.js"), 'labelFlagSection(s, s.q("#label-flag-badge"))'),
    ):
        built = read_static("js", "components", *module)
        assert badge in built and "flag: s.flag, notes: s.notes });" in built
    wire = read_static("js", "components", "label", "label-wire.js")
    assert wire.index("flagKey(s),") < wire.index("match: isLetter")  # Shift + M before the class search
    assert "flagKey(s)," in read_static("js", "components", "boxes", "box-shortcuts.js")
    assert "image.checked_at = null;" in read_static("js", "components", "label", "label-answer.js")
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="label-flag-badge" role="img" hidden' in page
    css = read_static("css", "flags.css")
    assert ".label-flag-badge {" in css
    phone = (
        "dialog:has(.flag-note) .dialog-foot .btn, .lightbox-flag .btn, .flag-note { min-block-size: 44px; }"
    )
    assert phone in css
