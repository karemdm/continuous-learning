# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "dialog.js")

SETUP = """
const buttons = (dialog) => [...dialog.querySelectorAll("button")];
const footButtons = (dialog) => [...dialog.querySelector(".dialog-foot").querySelectorAll("button")];
const labels = (dialog) => footButtons(dialog).map((button) => button.textContent);
"""


@needs_node
def test_every_dialog_is_removed_without_waiting_for_the_close_event():
    # the built-in browser of the desktop app does not always fire `close`
    shown = dom_run(
        MODULE,
        SETUP
        + """
        Element.prototype.close = function () { this.open = false; };
        const log = [];
        const { element } = mod.openDialog({ title: "T", body: "body", actions: [{ label: "Go" }], onClose: () => log.push("closed") });
        const open = document.body.contains(element);
        footButtons(element)[0].click();
        const afterButton = { inPage: document.body.contains(element), log: [...log] };
        const second = mod.openDialog({ title: "U", body: "x", onClose: () => log.push("second") });
        second.element.open = false;
        second.element.dispatchEvent(new Event("cancel"));
        await new Promise((done) => setTimeout(done, 10));
        return { open, afterButton, escapedInPage: document.body.contains(second.element), log };
        """,
    )
    assert shown["open"] is True
    assert shown["afterButton"] == {"inPage": False, "log": ["closed"]}
    assert shown["escapedInPage"] is False and shown["log"] == ["closed", "second"]


@needs_node
def test_the_clean_up_runs_once_when_the_close_event_also_fires():
    count = dom_run(
        MODULE,
        SETUP
        + """
        let runs = 0;
        const dialog = document.createElement("dialog");
        const close = mod.closeAndClean(dialog, () => { runs += 1; });
        close();
        dialog.dispatchEvent(new Event("close"));
        close();
        return runs;
        """,
    )
    assert count == 1


@needs_node
def test_enter_in_a_field_presses_the_primary_button_of_the_open_dialog_and_other_keys_do_not():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const clicks = [];
        const { element } = mod.openDialog({ title: "T", body: "b", actions: [{ label: "Go", kind: "primary", onClick: () => clicks.push("go") }] });
        element.setAttribute("open", "");
        const keyed = (key) => ({ key, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } });
        const other = keyed("a");
        mod.confirmOnEnter(other);
        const enter = keyed("Enter");
        mod.confirmOnEnter(enter);
        return { clicks, otherPrevented: other.defaultPrevented, enterPrevented: enter.defaultPrevented, open: document.body.contains(element) };
        """,
    )
    assert shown["clicks"] == ["go"] and shown["enterPrevented"] is True and shown["otherPrevented"] is False


@needs_node
def test_a_dialog_with_actions_has_a_close_button_before_them_and_one_without_has_the_x_alone():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const first = mod.openDialog({ title: "One", body: "a", actions: [{ label: "Save" }, { label: "Back", start: true }] });
        const second = mod.openDialog({ title: "Two", body: "b", closeButton: false, actions: [{ label: "Go" }] });
        const third = mod.openDialog({ title: "Three", body: "c" });
        return {
          bare: { foot: third.element.querySelector(".dialog-foot"), x: third.element.querySelector(".dialog-head button") !== null },
          labels: labels(first.element),
          start: footButtons(first.element)[2].classList.contains("dialog-foot-start"),
          firstGone: document.body.contains(first.element),
          secondLabels: labels(second.element),
          title: second.element.querySelector(".dialog-title").textContent,
          labelled: second.element.getAttribute("aria-labelledby") === second.element.querySelector(".dialog-title").id,
          x: second.element.querySelector(".dialog-head").querySelector("button").getAttribute("aria-label"),
        };
        """,
    )
    assert shown["labels"] == ["ui.close", "Save", "Back"] and shown["start"] is True
    assert shown["firstGone"] is False and shown["secondLabels"] == ["Go"]
    assert shown["bare"] == {
        "foot": None,
        "x": True,
    }  # no action: the X is the one way out, and no empty footer
    assert shown["title"] == "Two" and shown["labelled"] is True and shown["x"] == "ui.close"


@needs_node
def test_a_double_click_on_an_action_runs_it_once_even_when_the_form_turns_the_button_on():
    # the form check of a dialog turns its button on again, so the button alone cannot stop a double click
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let runs = 0;
        let release;
        const hold = new Promise((done) => { release = done; });
        let button = null;
        const { element } = mod.openDialog({
          title: "T", body: "b",
          actions: [{ label: "Send", onClick: async () => { runs += 1; button.disabled = false; await hold; } }],
        });
        button = footButtons(element)[1];
        button.click();
        button.click();
        const during = { runs, open: element.open };
        release();
        await tick();
        await tick();
        return { during, runs, open: element.open, inPage: document.body.contains(element) };
        """,
    )
    assert shown["during"] == {"runs": 1, "open": True}
    assert shown["runs"] == 1 and shown["inPage"] is False


@needs_node
def test_an_action_that_returns_false_keeps_the_dialog_open_and_can_run_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let runs = 0;
        const { element } = mod.openDialog({
          title: "T", body: "b", actions: [{ label: "Send", onClick: () => { runs += 1; return runs < 2 ? false : undefined; } }],
        });
        const send = footButtons(element)[1];
        send.click();
        await tick();
        const afterFirst = { runs, inPage: document.body.contains(element), disabled: send.disabled };
        send.click();
        await tick();
        return { afterFirst, runs, inPage: document.body.contains(element) };
        """,
    )
    assert shown["afterFirst"] == {"runs": 1, "inPage": True, "disabled": False}
    assert shown["runs"] == 2 and shown["inPage"] is False


@needs_node
def test_the_focus_goes_to_the_first_control_stays_inside_and_returns_to_the_opener():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const opener = document.createElement("button");
        document.body.append(opener);
        opener.focus();
        const field = document.createElement("input");
        const { element } = mod.openDialog({ title: "T", body: field, actions: [{ label: "Save" }] });
        const focused = document.activeElement === field;
        const last = footButtons(element).at(-1);
        last.focus();
        const tab = new Event("keydown", { bubbles: true, cancelable: true });
        tab.key = "Tab";
        tab.shiftKey = false;
        last.dispatchEvent(tab);
        const wrapped = { prevented: tab.defaultPrevented, onFirst: document.activeElement === element.querySelector("button") };
        element.dispatchEvent(Object.assign(new Event("click", { bubbles: true }), {}));
        return { focused, wrapped, inPage: document.body.contains(element), back: document.activeElement === opener };
        """,
    )
    assert shown["focused"] is True
    assert shown["wrapped"] == {"prevented": True, "onFirst": True}
    assert shown["inPage"] is False and shown["back"] is True


@needs_node
def test_a_question_answers_with_its_action_waits_while_the_action_says_no_and_gives_none_when_closed():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let ready = false;
        const asked = mod.askDialog({ title: "T", body: "b", action: { label: "Go" }, answer: () => (ready ? { go: 1 } : false), none: null });
        const dialog = document.querySelector("dialog");
        footButtons(dialog).at(-1).click();
        await new Promise((done) => setTimeout(done, 0));
        const openWhileNo = document.body.contains(dialog);
        ready = true;
        footButtons(dialog).at(-1).click();
        const yes = await asked;
        const closed = mod.askDialog({ title: "U", body: "b", action: { label: "Go" }, none: null });
        footButtons(document.querySelector("dialog"))[0].click();
        return { openWhileNo, yes, no: await closed };
        """,
    )
    assert shown["openWhileNo"] is True and shown["yes"] == {"go": 1} and shown["no"] is None
