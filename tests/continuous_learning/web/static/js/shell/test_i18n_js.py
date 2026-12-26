from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "i18n.js")

SETUP = """
const words = {
  "ui.count.one": "{count} image", "ui.count.other": "{count} images",
  "ui.mixed": "{n} {n:image|images} of {total} {total:file|files}",
};
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => words });
"""


@needs_node
def test_zero_takes_the_plural_form_of_a_count_in_both_languages():
    # pt-BR puts 0 with one, so the task line read "0 imagem · 0 task"
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const shown = {};
        for (const code of ["en", "pt"]) {
          await mod.setLanguage(code, false);
          shown[code] = [0, 1, 2].map((count) => mod.t("ui.count", { count }));
        }
        return shown;
        """,
    )
    assert shown["en"] == ["0 images", "1 image", "2 images"]
    assert shown["pt"] == ["0 images", "1 image", "2 images"]


@needs_node
def test_a_text_chooses_its_words_inline_by_a_count():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await mod.setLanguage("pt", false);
        return [[0, 1], [1, 5], [2, 1]].map(([n, total]) => mod.t("ui.mixed", { n, total }));
        """,
    )
    assert shown == [
        "0 images of 1 file",
        "1 image of 5 files",
        "2 images of 1 file",
    ]


@needs_node
def test_a_count_already_written_with_separators_still_picks_the_plural_key():
    # a count passed as "20" or "1,234" must read the .one or .other text, never show the bare key
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await mod.setLanguage("en", false);
        return ["1", "20", "1,234", "1.234"].map((count) => mod.t("ui.count", { count }));
        """,
    )
    assert shown == ["1 image", "20 images", "1,234 images", "1.234 images"]


@needs_node
def test_a_missing_text_shows_its_key_and_a_number_follows_the_language():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        words["ui.score"] = "score {value}";
        await mod.setLanguage("pt", false);
        const pt = mod.t("ui.score", { value: 0.78 });
        await mod.setLanguage("en", false);
        return [mod.t("ui.absent"), pt, mod.t("ui.score", { value: 0.78 }), mod.hasText("ui.score")];
        """,
    )
    assert shown == ["ui.absent", "score 0,78", "score 0.78", True]


@needs_node
def test_a_chosen_language_is_kept_for_the_server_page_but_the_first_one_is_not():
    cookies = dom_run(
        MODULE,
        SETUP
        + """
        document.cookie = "";
        await mod.setLanguage("pt", false);
        const first = document.cookie;
        await mod.setLanguage("pt");
        return [first, document.cookie];
        """,
    )
    assert cookies[0] == "" and cookies[1].startswith("cl_lang=pt;")


@needs_node
def test_the_page_hidden_for_its_first_language_is_shown_once_translated_or_when_the_texts_fail():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const root = document.documentElement;
        root.dataset.langPending = "";
        await mod.initI18n();
        const translated = "langPending" in root.dataset;
        root.dataset.langPending = "";
        globalThis.fetch = async () => ({ ok: false, status: 500 });
        const failed = await mod.initI18n().then(() => "loaded", () => "failed");
        return [translated, failed, "langPending" in root.dataset];
        """,
    )
    assert shown == [False, "failed", False]
