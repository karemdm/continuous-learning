# ruff: noqa: E501 (lines of JavaScript)
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "learn-consent.js")


@needs_node
def test_the_download_consent_dialog_says_how_big_the_download_is():
    """Weights and examples both show the size; an unknown size is not written."""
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
    assert "ui.learn.consent.size" in weights and "ui.learn.consent.size" not in unknown
    assert "ui.example.consent.size" in example and "ui.example.consent.source" in example


def test_the_size_of_the_download_has_no_hardware_or_timing_word():
    for lang in ("pt", "en"):
        for area in ("learn", "example"):
            text = texts(lang)[f"ui.{area}.consent.size"]
            assert "{size}" in text and not re.search(r"GPU|CPU|second|segundo|minut|hour|hora", text)
