from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "data", "data-drop.js")

PAGE = """
globalThis.CSS = { escape: (v) => String(v) };
const requests = [];
globalThis.fetch = async (url) => {
  requests.push(String(url));
  return { ok: true, status: 200, json: async () => ({ tasks: [] }), headers: new Headers() };
};
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastTexts = () => toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim());
const overlay = document.createElement("div");
overlay.id = "drop-overlay";
overlay.hidden = true;
const root = document.createElement("div");
root.append(overlay);
const s = {
  project: { id: "p1", type: "classification" },
  tasks: [],
  session: null,
  dropDepth: 0,
  signal: new AbortController().signal,
  q: (selector) => root.querySelector(selector),
};
const files = (...names) => ({
  types: ["Files"],
  files: names.map((name) => ({ name })),
  items: [],
  dropEffect: "",
});
const send = (type, transfer) => {
  const event = new Event(type, { bubbles: true, cancelable: true });
  event.dataTransfer = transfer;
  document.dispatchEvent(event);
  return event;
};
mod.wireDrop(s);
"""


@needs_node
def test_dragging_files_over_the_page_shows_the_overlay_and_leaving_hides_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const entered = send("dragenter", files("a.png"));
        const over = overlay.hidden;
        send("dragenter", files("a.png"));
        send("dragleave");
        const stillOver = overlay.hidden;
        send("dragleave");
        return { prevented: entered.defaultPrevented, over, stillOver, gone: overlay.hidden,
          depth: s.dropDepth };
        """,
    )
    assert shown == {"prevented": True, "over": False, "stillOver": False, "gone": True, "depth": 0}


@needs_node
def test_dragging_text_or_dragging_while_an_import_runs_does_not_show_the_overlay():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const text = send("dragenter", { types: ["text/plain"], files: [], items: [] });
        const textShown = overlay.hidden;
        s.session = { id: "running" };
        send("dragenter", files("a.png"));
        const busy = overlay.hidden;
        const transfer = files("a.png");
        const over = send("dragover", transfer);
        return { textPrevented: text.defaultPrevented, textShown, busy, effect: transfer.dropEffect,
                 overPrevented: over.defaultPrevented };
        """,
    )
    assert shown == {
        "textPrevented": False,
        "textShown": True,
        "busy": True,
        "effect": "none",
        "overPrevented": True,
    }


@needs_node
def test_a_drag_over_the_page_says_files_are_copied_so_the_browser_does_not_open_them():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const transfer = files("a.png");
        const event = send("dragover", transfer);
        const text = { types: ["text/plain"], files: [], items: [], dropEffect: "" };
        const other = send("dragover", text);
        return { effect: transfer.dropEffect, prevented: event.defaultPrevented,
                 otherEffect: text.dropEffect, otherPrevented: other.defaultPrevented };
        """,
    )
    assert shown == {"effect": "copy", "prevented": True, "otherEffect": "", "otherPrevented": False}


@needs_node
def test_dropping_an_image_hides_the_overlay_and_opens_the_dialog_that_adds_the_files():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        send("dragenter", files("a.png"));
        const dropped = send("drop", files("a.png", "b.png"));
        await tick();
        await tick();
        return { prevented: dropped.defaultPrevented, hidden: overlay.hidden, depth: s.dropDepth,
                 dialogs: document.querySelectorAll("dialog").length, toasts: toastTexts() };
        """,
    )
    assert shown["prevented"] is True and shown["hidden"] is True and shown["depth"] == 0
    assert shown["dialogs"] == 1 and shown["toasts"] == []


@needs_node
def test_dropping_while_a_dialog_is_open_or_an_import_runs_does_not_start_an_upload():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const dialog = document.createElement("dialog");
        dialog.setAttribute("open", "");
        document.body.append(dialog);
        send("drop", files("a.png"));
        await tick();
        const dialogs = document.querySelectorAll("dialog").length;
        dialog.remove();
        s.session = { id: "running" };
        send("drop", files("a.png"));
        await tick();
        await tick();
        return { dialogs, afterBusy: document.querySelectorAll("dialog").length, toasts: toastTexts() };
        """,
    )
    assert shown["dialogs"] == 1 and shown["afterBusy"] == 0
    assert "ui.data.busy" in " ".join(shown["toasts"])


@needs_node
def test_dropping_files_that_are_not_images_says_there_is_nothing_to_import():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const dropped = send("drop", { types: ["Files"], files: [], items: [] });
        await tick();
        await tick();
        return { prevented: dropped.defaultPrevented, toasts: toastTexts(),
          dialogs: document.querySelectorAll("dialog").length };
        """,
    )
    assert shown["prevented"] is True and shown["dialogs"] == 0
    assert "ui.data.no_images" in " ".join(shown["toasts"])
