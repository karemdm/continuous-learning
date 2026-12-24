import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "label", "label-empty.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
KEYS = (
    "ui.label.no_classes",
    "ui.label.no_classes_title",
    "ui.label.go_project",
)
BOOKS = json.dumps({lang: {key: texts(lang)[key] for key in KEYS} for lang in ("en", "pt")})


@needs_node
def test_the_empty_state_of_label_follows_the_language_until_its_page_is_left():
    shown = dom_run(
        MODULE,
        "const books = "
        + BOOKS
        + """;
        globalThis.fetch = async (url) => ({ ok: true, status: 200,
          json: async () => books[String(url).includes("pt") ? "pt" : "en"] });
        const i18n = await import("""
        + I18N_URL
        + """);
        await i18n.setLanguage("pt", false);
        const root = document.createElement("div");
        for (const [tag, id] of [["section", "label-empty"], ["h2", "label-empty-title"],
          ["p", "label-empty-text"], ["a", "label-empty-link"]]) {
          const node = document.createElement(tag);
          node.setAttribute("id", id);
          root.append(node);
        }
        const leave = new AbortController();
        mod.showLabelEmpty(root, leave.signal, "ui.label.no_classes", "ui.label.go_project", "#/x");
        const part = (n) => root.querySelector(`#label-empty-${n}`).textContent;
        const read = () => ["title", "text", "link"].map(part);
        const before = read();
        await i18n.setLanguage("en", false);
        document.dispatchEvent(new CustomEvent("cl:language"));
        const english = read();
        leave.abort();
        await i18n.setLanguage("pt", false);
        document.dispatchEvent(new CustomEvent("cl:language"));
        return [before, english, read()];
        """,
    )
    before, english, after = shown
    assert before != english and english == after
    assert english[0] == texts("en")["ui.label.no_classes_title"]


@needs_node
def test_nothing_to_label_shows_the_step_that_is_missing_first():
    shown = dom_run(
        MODULE,
        """
        localStorage.setItem("cl.project", "p4");
        const shownFor = (summary, classes) => {
          const root = document.createElement("div");
          for (const [tag, id] of [["section", "label-empty"], ["h2", "label-empty-title"],
            ["p", "label-empty-text"], ["a", "label-empty-link"]]) {
            const node = document.createElement(tag);
            node.setAttribute("id", id);
            root.append(node);
          }
          const shown = mod.showNoWork(root, new AbortController().signal, summary, classes);
          const box = root.querySelector("#label-empty");
          return [shown, box.dataset.textKey ?? null, box.dataset.linkKey ?? null,
            root.querySelector("#label-empty-link").getAttribute("href")];
        };
        const some = [{ id: "c1" }];
        return [shownFor({ total_images: 0 }, []), shownFor({ total_images: 4 }, []),
          shownFor({ total_images: 0 }, some), shownFor({ total_images: 0, kept: 2 }, some),
          shownFor({ total_images: 4 }, some)];
        """,
    )
    assert [row[:3] for row in shown] == [
        [True, "ui.label.nothing_yet", "ui.label.go_project"],
        [True, "ui.label.no_classes", "ui.label.go_project"],
        [True, "ui.label.no_images", "ui.label.go_data"],
        [True, "ui.label.all_kept", "ui.label.go_data"],
        [False, None, None],
    ]
    assert "focus=classes" in shown[0][3] and shown[2][3] == "#/p/p4/data"
