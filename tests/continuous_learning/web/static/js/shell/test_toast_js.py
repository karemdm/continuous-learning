# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("shell", "toast.js")

SETUP = """
const region = document.createElement("div");
region.setAttribute("id", "toasts");
document.body.append(region);
const windowListeners = {};
window.addEventListener = (type, fn) => { (windowListeners[type] ??= []).push(fn); };
window.removeEventListener = (type, fn) => {
  windowListeners[type] = (windowListeners[type] ?? []).filter((item) => item !== fn);
};
globalThis.MutationObserver = class { observe() {} disconnect() {} };
const texts = () => region.children.map((toast) => toast.querySelector(".toast-message").textContent);
"""


@needs_node
def test_a_review_answer_replaces_the_toast_of_the_one_before():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.showToast("accepted a", { group: "review-answer" });
        mod.showToast("saved");
        mod.showToast("rejected b", { group: "review-answer" });
        return texts();
        """,
    )
    assert shown == ["saved", "rejected b"]


@needs_node
def test_over_the_bar_under_the_image_only_the_newest_toast_stays():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        region.classList.add("toasts-over");
        mod.showToast("first");
        mod.showToast("second");
        const over = texts();
        region.classList.remove("toasts-over");
        mod.showToast("third");
        return { over, after: texts() };
        """,
    )
    assert shown == {"over": ["second"], "after": ["second", "third"]}


@needs_node
def test_a_toast_says_its_kind_unless_plain_keeps_one_sentence_and_the_oldest_leaves_first():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const ok = mod.showToast("done it", { kind: "ok" });
        const plain = mod.showToast("one sentence", { kind: "error", plain: true });
        const info = mod.showToast("fyi");
        const kinds = [ok, plain, info].map((toast) => [toast.className, toast.querySelector(".toast-kind")?.textContent ?? null]);
        for (let n = 0; n < 5; n += 1) mod.showToast(`extra ${n}`);
        return { kinds, left: texts() };
        """,
    )
    assert shown["kinds"] == [
        ["toast toast-ok", "ui.toast.ok"],
        ["toast toast-error", None],
        ["toast toast-info", None],
    ]
    assert shown["left"] == ["extra 3", "extra 4"]


@needs_node
def test_a_toast_goes_away_on_its_own_waits_while_the_pointer_is_on_it_and_can_be_closed():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.showToast("quick", { timeout: 20 });
        const held = mod.showToast("held", { timeout: 20 });
        held.dispatchEvent(new Event("pointerenter"));
        await new Promise((done) => setTimeout(done, 60));
        const whileHeld = texts();
        held.dispatchEvent(new Event("pointerleave"));
        const sticky = mod.showToast("sticky", { timeout: 0 });
        const closed = mod.showToast("closed", { timeout: 0 });
        closed.querySelector("button").click();
        return { whileHeld, sticky: region.contains(sticky), closed: region.contains(closed) };
        """,
    )
    assert shown["whileHeld"] == ["held"] and shown["sticky"] is True and shown["closed"] is False


@needs_node
def test_an_action_runs_once_and_closes_the_toast():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let undone = 0;
        const toast = mod.showToast("deleted", { actionLabel: "Undo", onAction: () => { undone += 1; } });
        const buttons = toast.querySelectorAll("button");
        buttons[0].click();
        return { labels: buttons.map((b) => b.textContent), undone, left: texts() };
        """,
    )
    assert shown == {"labels": ["Undo", ""], "undone": 1, "left": []}


@needs_node
def test_an_undo_toast_goes_away_with_its_screen_and_the_toasts_of_an_image_with_the_image():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.showToast("undo me", { actionLabel: "Undo", onAction() {}, timeout: 0 });
        mod.showToast("plain", { timeout: 0 });
        mod.dismissActionToasts();
        const afterScreen = texts();
        mod.showToast("answer", { group: "review-answer", timeout: 0 });
        mod.dismissToastGroups(["review-answer", "review-notice"]);
        return { afterScreen, afterImage: texts() };
        """,
    )
    assert shown["afterScreen"] == ["plain"]
    assert shown["afterImage"] == ["plain"]


@needs_node
def test_on_a_phone_the_toasts_stay_above_the_answers_of_a_review():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const target = document.createElement("div");
        target.rect = { left: 40, top: 700, right: 300, bottom: 760, width: 260, height: 60 };
        document.body.append(target);
        const answers = document.createElement("div");
        answers.className = "label-current";
        answers.rect = { left: 0, top: 650, right: 400, bottom: 700, width: 400, height: 50 };
        document.body.append(answers);
        const controller = new AbortController();
        mod.anchorToasts(target, controller.signal);
        const style = (name) => region.style.getPropertyValue(name);
        const placed = { bottom: style("--toast-bottom"), left: style("--toast-left"), lift: style("--toast-lift"), anchored: region.classList.contains("toasts-anchored") };
        answers.rect = { left: 0, top: -90, right: 400, bottom: -40, width: 400, height: 50 };
        windowListeners.resize.forEach((fn) => fn());
        const scrolledAway = style("--toast-lift");
        controller.abort();
        return { placed, scrolledAway, after: [style("--toast-bottom"), style("--toast-left")], anchored: region.classList.contains("toasts-anchored") };
        """,
    )
    assert shown["placed"] == {"bottom": "108px", "left": "40px", "lift": "158px", "anchored": True}
    assert shown["scrolledAway"] == "" and shown["after"] == ["", ""] and shown["anchored"] is False


@needs_node
def test_a_side_panel_beside_the_target_takes_the_toasts_over_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const target = document.createElement("div");
        target.rect = { left: 40, top: 700, right: 900, bottom: 760, width: 860, height: 60 };
        document.body.append(target);
        globalThis.innerWidth = 1440;
        const side = document.createElement("aside");
        side.rect = { left: 920, top: 100, right: 1340, bottom: 780, width: 420, height: 680 };
        document.body.append(side);
        const controller = new AbortController();
        mod.anchorToasts(target, controller.signal, side);
        const style = (name) => region.style.getPropertyValue(name);
        const placed = { right: style("--toast-right"), width: style("--toast-width"), beside: region.classList.contains("toasts-beside") };
        side.rect = { left: 0, top: 800, right: 900, bottom: 1200, width: 900, height: 400 };
        windowListeners.resize.forEach((fn) => fn());
        const stacked = region.classList.contains("toasts-beside");
        controller.abort();
        return { placed, stacked, after: [style("--toast-right"), style("--toast-width")] };
        """,
    )
    assert shown["placed"] == {"right": "100px", "width": "420px", "beside": True}
    assert shown["stacked"] is False and shown["after"] == ["", ""]


@needs_node
def test_a_narrow_side_panel_leaves_the_toasts_in_a_free_row_under_the_lines_below_the_bar():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const stage = document.createElement("section");
        const work = document.createElement("div");
        work.rect = { left: 40, top: 100, right: 700, bottom: 690, width: 660, height: 590 };
        const target = document.createElement("div");
        target.rect = { left: 40, top: 700, right: 700, bottom: 750, width: 660, height: 50 };
        const line = document.createElement("div");
        line.rect = { left: 40, top: 755, right: 700, bottom: 790, width: 660, height: 35 };
        stage.append(work, target, line);
        document.body.append(stage);
        globalThis.innerHeight = 900;
        const side = document.createElement("aside");
        side.rect = { left: 720, top: 100, right: 1000, bottom: 780, width: 280, height: 680 };
        document.body.append(side);
        const controller = new AbortController();
        mod.anchorToasts(target, controller.signal, side);
        const style = (name) => region.style.getPropertyValue(name);
        const read = () => ({ over: region.classList.contains("toasts-over"), room: stage.hasAttribute("data-toast-room"), width: style("--toast-width"), top: style("--toast-top") });
        const withLine = read();
        line.rect = { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 };
        windowListeners.resize.forEach((fn) => fn());
        const alone = read();
        side.rect = { left: 720, top: 100, right: 1140, bottom: 780, width: 420, height: 680 };
        windowListeners.resize.forEach((fn) => fn());
        const beside = read();
        controller.abort();
        return { withLine, alone, beside, after: [read().over, read().room, read().width, read().top] };
        """,
    )
    # under the line of the suggestions (its slider and hint stay in view), or under the bar when it is alone
    assert shown["withLine"] == {"over": True, "room": True, "width": "660px", "top": "790px"}
    assert shown["alone"] == {"over": True, "room": True, "width": "660px", "top": "750px"}
    # a wide panel takes them: no free row
    assert shown["beside"]["over"] is False and shown["beside"]["room"] is False
    assert shown["after"] == [False, False, "", ""]


@needs_node
def test_a_short_window_keeps_no_free_row_for_the_toasts_so_the_image_keeps_its_height():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const stage = document.createElement("section");
        const target = document.createElement("div");
        target.rect = { left: 40, top: 650, right: 680, bottom: 690, width: 640, height: 40 };
        stage.append(target);
        document.body.append(stage);
        globalThis.innerHeight = 768;
        const side = document.createElement("aside");
        side.rect = { left: 700, top: 100, right: 980, bottom: 760, width: 280, height: 660 };
        document.body.append(side);
        const controller = new AbortController();
        mod.anchorToasts(target, controller.signal, side);
        const style = (name) => region.style.getPropertyValue(name);
        const short = { over: region.classList.contains("toasts-over"), room: stage.hasAttribute("data-toast-room"), bottom: style("--toast-bottom") };
        globalThis.innerHeight = 1000;
        windowListeners.resize.forEach((fn) => fn());
        const tall = [region.classList.contains("toasts-over"), stage.hasAttribute("data-toast-room")];
        controller.abort();
        return { short, tall };
        """,
    )
    # above the bar, over the foot of the image for the seconds they stay; a tall window keeps the free row
    assert shown["short"] == {"over": False, "room": False, "bottom": "126px"}
    assert shown["tall"] == [True, True]


def test_toasts_under_the_bar_stay_inside_the_window():
    css = read_static("css", "app.css")
    assert "inset-block: min(var(--toast-top), calc(100vh - 3.5rem)) auto;" in css


def test_the_lift_of_the_toasts_is_a_variable_of_the_style_sheet():
    assert "inset-block-end: var(--toast-lift, 4.5rem)" in read_static("css", "shell.css")
