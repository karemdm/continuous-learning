# ruff: noqa: E501 (lines of JavaScript)

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "learn-consent.js")


@needs_node
def test_the_download_consent_dialog_never_says_how_big_the_download_is():
    """Weights and examples show the licence, the source and where it is kept, never a size."""
    shown = dom_run(
        MODULE,
        """
        const facts = (params, what) => {
          mod.askConsent({ licence: "apache-2.0", component: "c", variant: "v", ...params }, "ui.learn.consent.accept", "", what);
          const dialog = document.querySelector("dialog");
          const items = dialog.querySelectorAll(".learn-consent-facts li").map((li) => li.textContent);
          dialog.querySelector(".dialog-foot button").click();
          return items;
        };
        return [facts({ bytes: 2048 }, "weights"), facts({ bytes: 0 }, "weights"), facts({ bytes: 5, source: "s" }, "example")];
        """,
    )
    weights, unknown, example = shown
    assert weights == unknown and not any("size" in item for item in [*weights, *example])
    assert "ui.example.consent.source" in example
    for lang in ("pt", "en"):
        assert not [key for key in texts(lang) if key.endswith(".consent.size")]


@needs_node
def test_the_question_names_the_model_as_the_server_labels_it_and_not_by_its_ids():
    script = """
        const { setLanguage } = await import("I18N_URL");
        globalThis.fetch = async () => ({ ok: true, json: async () => ({ "ui.learn.consent.body": "Download {name}" }) });
        await setLanguage("en", false);
        const body = (params, name) => {
          mod.askConsent({ licence: "apache-2.0", component: "dinov2", variant: "vits14", ...params }, "ui.learn.consent.accept", name);
          const dialog = document.querySelector("dialog");
          const text = dialog.querySelector("p").textContent;
          dialog.querySelector(".dialog-foot button").click();
          return text;
        };
        return [body({ label: "DINOv2 ViT-S/14" }), body({}), body({ label: "DINOv2 ViT-S/14" }, "Small")];
        """
    i18n = STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri()
    shown = dom_run(MODULE, script.replace("I18N_URL", i18n))
    assert shown == ["Download DINOv2 ViT-S/14", "Download dinov2 vits14", "Download Small"]
