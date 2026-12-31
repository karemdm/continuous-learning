from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "reference-bar.js")

SETUP = """
const calls = [];
const routes = {};
globalThis.fetch = async (path, init = {}) => {
  const method = init.method ?? "GET";
  calls.push({ method, path, body: init.body ? JSON.parse(init.body) : null });
  const hit = routes[`${method} ${path}`];
  const out = typeof hit === "function" ? hit() : hit;
  return {
    status: out?.status ?? 200,
    ok: (out?.status ?? 200) < 400,
    headers: { get: () => null },
    json: async () => out?.data ?? out ?? {},
  };
};
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastTexts = () => toasts.children.map((toast) => toast.textContent);
const settle = async () => { for (let i = 0; i < 6; i += 1) { await tick(); } };
const dialogOf = () => document.body.querySelector("dialog");
const press = (selector) => dialogOf().querySelector(selector).click();
const summary = (reference, labeled = 0) => {
  document.dispatchEvent(new CustomEvent("cl:queue"));  // the API forgets the summary it kept
  routes["GET /api/projects/p1/types/detection/labels/summary"] = { reference, labeled };
};
const make = (extra = {}) => {
  const log = { toggles: [], reserves: 0, counts: [] };
  const bar = mod.createReferenceBar({
    projectId: "p1", type: "detection", show: false,
    onToggle: (on) => log.toggles.push(on), onReserve: () => { log.reserves += 1; },
    onCount: (n) => log.counts.push(n), ...extra,
  });
  return { bar, log };
};
const part = (bar, selector) => bar.element.querySelector(selector);
"""


@needs_node
def test_the_line_is_hidden_until_the_counts_are_read_and_when_there_is_nothing_to_show():
    code = (
        SETUP
        + """
        const { bar } = make();
        const before = bar.element.hidden;
        summary({ total: 0, seen: 0, paired: 0, agree: 0 }, 0);
        await bar.reload();
        return [before, bar.element.hidden];
        """
    )
    assert dom_run(MODULE, code) == [True, True]


@needs_node
def test_kept_images_show_a_short_sentence_and_the_switch_with_the_saved_state():
    code = (
        SETUP
        + """
        summary({ total: 5, seen: 0, paired: 0, agree: 0 }, 0);
        const { bar, log } = make({ show: true });
        await bar.reload();
        const check = part(bar, "#show-reference");
        check.checked = false;
        check.dispatchEvent(new Event("change"));
        return {
          hidden: bar.element.hidden, note: part(bar, ".reference-note").textContent,
          noteHidden: part(bar, ".reference-note").hidden,
          switchHidden: part(bar, ".reference-toggle").hidden, toggles: log.toggles, counts: log.counts,
        };
        """
    )
    result = dom_run(MODULE, code)
    assert result["hidden"] is False and result["note"] == "ui.reference.kept_short"
    assert result["switchHidden"] is False and result["toggles"] == [False] and result["counts"] == [5]


@needs_node
def test_the_long_sentence_joins_kept_left_out_and_agreement_while_the_chip_is_on():
    code = (
        SETUP
        + """
        summary({ total: 5, seen: 2, paired: 4, agree: 3 }, 6);
        const { bar } = make();
        await bar.reload();
        bar.setActive(true);
        const note = part(bar, ".reference-note");
        const long = [note.textContent, note.title];
        summary({ total: 5, seen: 0, paired: 0, agree: 0 }, 6);
        await bar.reload();
        return [long, note.textContent];
        """
    )
    long, again = dom_run(MODULE, code)
    assert long[0] == "ui.reference.total ui.reference.seen ui.reference.agreement" and long[1] == long[0]
    assert again == "ui.reference.total"


@needs_node
def test_the_keep_some_button_shows_only_with_labelled_images_and_asks_to_reserve():
    code = (
        SETUP
        + """
        summary({ total: 0, seen: 0, paired: 0, agree: 0 }, 3);
        const { bar, log } = make();
        await bar.reload();
        const shown = [part(bar, "#reserve-open").hidden, part(bar, ".reference-note").textContent];
        part(bar, "#reserve-open").click();
        summary({ total: 2, seen: 0, paired: 0, agree: 0 }, 0);
        await bar.reload();
        return [shown, log.reserves, part(bar, "#reserve-open").hidden];
        """
    )
    shown, reserves, hidden_without_labels = dom_run(MODULE, code)
    assert shown == [False, "ui.reference.none"] and reserves == 1 and hidden_without_labels is True


@needs_node
def test_the_notice_that_nothing_is_kept_can_be_closed_and_stays_closed_for_the_project():
    code = (
        SETUP
        + """
        summary({ total: 0, seen: 0, paired: 0, agree: 0 }, 3);
        const first = make();
        await first.bar.reload();
        const open = first.bar.element.hidden;
        part(first.bar, ".reference-close").click();
        const second = make();
        await second.bar.reload();
        return [open, first.bar.element.hidden, localStorage.getItem("cl.reference_none_closed_p1_detection"),
                second.bar.element.hidden];
        """
    )
    assert dom_run(MODULE, code) == [False, True, "1", True]


@needs_node
def test_a_failed_read_hides_the_line_and_reports_no_count():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/types/detection/labels/summary"] = { status: 500,
          data: { code: "boom" } };
        const { bar, log } = make();
        await bar.reload();
        return [bar.element.hidden, log.counts];
        """
    )
    assert dom_run(MODULE, code) == [True, [None]]


@needs_node
def test_the_line_steps_aside_under_to_review_whose_toggle_counts_the_kept_images():
    code = (
        SETUP
        + """
        const { bar } = make();
        summary({ total: 20, seen: 0, paired: 0, agree: 0 }, 14);
        await bar.reload();
        const shown = bar.element.hidden;
        bar.setReviewing(true);
        const reviewing = bar.element.hidden;
        bar.setReviewing(false);
        return [shown, reviewing, bar.element.hidden];
        """
    )
    assert dom_run(MODULE, code) == [False, True, False]


@needs_node
def test_an_anomaly_project_with_nothing_kept_asks_for_defect_images_too():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/types/anomaly/labels/summary"] = {
          reference: { total: 0, seen: 0, paired: 0, agree: 0 }, labeled: 12 };
        const { bar } = make({ type: "anomaly" });
        await bar.reload();
        return part(bar, ".reference-note").textContent;
        """
    )
    assert dom_run(MODULE, code) == "ui.reference.none_anomaly"
