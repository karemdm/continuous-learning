# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "label-flags.js")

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
s.flag = mod.labelFlagSection(s, badge);
document.body.append(s.flag.element);
s.flag.show(images[0]);
"""


@needs_node
def test_flagging_the_image_on_screen_shows_the_badge_and_the_note_in_the_info_tab():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const before = badge.hidden;
        s.flag.element.querySelector("input, textarea").value = "check the class";
        s.flag.element.querySelector(".flag-add").click();
        await settle();
        const state = s.flag.element.querySelector(".lightbox-flag-state").textContent;
        const after = [badge.hidden, badge.querySelector(".label-flag-text").textContent, images[0].flag.note, state];
        s.flag.element.querySelector(".flag-remove").click();
        await settle();
        return { before, after, removed: [badge.hidden, images[0].flag], sent: sent.map(([url, body]) => [url, body.note ?? null]), flagged };
        """,
    )
    assert shown["before"] is True
    assert shown["after"] == [False, "ui.flags.badge", "check the class", "ui.flags.flagged_at_note"]
    assert shown["removed"] == [True, None] and shown["flagged"] == ["add", "remove"]
    assert shown["sent"] == [
        ["/api/projects/p1/flags/add", "check the class"],
        ["/api/projects/p1/flags/remove", None],
    ]


@needs_node
def test_shift_m_opens_the_info_tab_on_the_note_of_the_flag():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const key = mod.flagKey(s);
        const press = (shiftKey) => key.match({ code: "KeyM", key: shiftKey ? "M" : "m", shiftKey });
        const matches = [press(true), press(false)];
        key.handler();
        return { matches, tabs, focused: document.activeElement === s.flag.element.querySelector("input, textarea") };
        """,
    )
    assert shown == {"matches": [True, False], "tabs": ["info"], "focused": True}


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
