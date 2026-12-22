from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "review-orphans.js")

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
const BASE = "/api/projects/p1/types/classification";
"""


@needs_node
def test_the_line_has_an_icon_and_the_text_and_a_clear_button_that_passes_the_count():
    code = (
        SETUP
        + """
        const seen = [];
        const parts = mod.orphanParts((count) => seen.push(count), 7);
        parts[2].click();
        return [parts.map((part) => part.tagName + "." + part.className), parts[1].textContent,
          parts[1].title, seen];
        """
    )
    classes, text, title, seen = dom_run(MODULE, code)
    assert classes[0].endswith("review-source-icon") and classes[1].endswith("review-source-text")
    assert classes[2].startswith("BUTTON") and text == title == "ui.review.orphaned.text" and seen == [7]


@needs_node
def test_without_a_handler_the_line_only_says_where_the_suggestions_come_from():
    assert dom_run(MODULE, "return mod.orphanParts(null, 3).length;") == 2


@needs_node
def test_clearing_asks_first_then_posts_clears_and_calls_after_once_it_is_removed():
    code = (
        SETUP
        + """
        routes[`POST ${BASE}/suggestions/clear`] = { cleared: 4 };
        let after = 0;
        mod.clearOrphans(BASE, 4, () => { after += 1; });
        const asked = [calls.length, dialogOf().querySelector(".dialog-title").textContent];
        press(".dialog-foot .btn-danger");
        await settle();
        return { asked, calls, after, toast: toastTexts()[0], open: dialogOf() !== null };
        """
    )
    result = dom_run(MODULE, code)
    assert result["asked"] == [0, "ui.review.orphaned.title"]
    assert [call["method"] for call in result["calls"]] == ["POST"] and result["after"] == 1
    assert "ui.review.orphaned.done" in result["toast"] and result["open"] is False


@needs_node
def test_a_refusal_stays_in_the_dialog_and_does_not_call_after():
    code = (
        SETUP
        + """
        routes[`POST ${BASE}/suggestions/clear`] = { status: 409, data: { code: "busy", detail: "in use" } };
        let after = 0;
        mod.clearOrphans(BASE, 2, () => { after += 1; });
        press(".dialog-foot .btn-danger");
        await settle();
        return [dialogOf() !== null, dialogOf().querySelector(".field-error").textContent, after,
          toastTexts().length];
        """
    )
    assert dom_run(MODULE, code) == [True, "in use", 0, 0]
