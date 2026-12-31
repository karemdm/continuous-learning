# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
WORDS = json.dumps(
    {key: text for key, text in texts("en").items() if key.startswith("ui.boxreview.threshold.")}
)


@needs_node
def test_the_errors_toggle_has_the_compare_icon_and_a_name():
    # an unlabeled eye icon
    shown = dom_run(
        ("components", "boxes", "box-error-layer.js"),
        """
        const host = document.createElement("div");
        const layer = mod.createErrorLayer({ host, base: "/api/projects/p1", imageId: () => null, onChange() {},
          words: (key, params) => `${key}:${params.model}` });
        const hidden = layer.button.hidden;
        layer.setModel(3);
        const path = layer.button.querySelector("svg path").getAttribute("d");
        return { hidden, shown: !layer.button.hidden, title: layer.button.title, label: layer.button.getAttribute("aria-label"), path, key: layer.button.getAttribute("aria-keyshortcuts") };
        """,
    )
    assert shown["hidden"] is True and shown["shown"] is True
    assert shown["title"] == shown["label"] == "ui.labelerrors.hint:3"
    assert shown["path"].startswith("M9 4H5v16h4")  # Compare: never the triangle of Uncertain
    assert shown["key"] == "W"  # the key of `box.errors`; E corrects a suggestion


@needs_node
def test_the_count_of_the_threshold_bar_takes_the_plural_of_its_total():
    # "1 of 1 boxes"
    shown = dom_run(
        ("components", "boxes", "box-threshold.js"),
        "globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ("
        + WORDS
        + ") });\nawait (await import("
        + I18N_URL
        + """)).setLanguage("en", false);
        const bar = mod.createBoxThreshold({ projectId: "p1", onChange() {}, onAcceptAll() {}, onBatch() {} });
        bar.setSteps([0.5]);
        const count = bar.element.querySelector(".threshold-count");
        bar.setTally({ shown: 1, total: 1, acceptable: 1 });
        const one = count.textContent;
        bar.setTally({ shown: 1, total: 2, acceptable: 1 });
        return [one, count.textContent];
        """,
    )
    english = texts("en")
    assert shown == [
        english["ui.boxreview.threshold.count.one"].replace("{shown}", "1").replace("{total}", "1"),
        english["ui.boxreview.threshold.count.other"].replace("{shown}", "1").replace("{total}", "2"),
    ]
    assert shown[0] != shown[1]


@needs_node
def test_the_toggle_stays_hidden_where_the_server_does_not_compare():
    # segmentation: the comparison is of boxes only
    shown = dom_run(
        ("components", "boxes", "box-error-layer.js"),
        """
        const layer = mod.createErrorLayer({ host: document.createElement("div"), base: "/api/projects/p1",
          imageId: () => "a", onChange() {}, comparable: false });
        layer.setModel(1);
        return layer.button.hidden;
        """,
    )
    assert shown is True


@needs_node
def test_a_failed_answer_says_so_instead_of_a_blank_layer():
    shown = dom_run(
        ("components", "boxes", "box-error-layer.js"),
        """
        globalThis.fetch = async () => ({ ok: false, status: 500, headers: new Headers(), json: async () => ({}) });
        const layer = mod.createErrorLayer({ host: document.createElement("div"), base: "/api/projects/p1",
          imageId: () => "a", onChange() {} });
        layer.setModel(1);
        layer.toggle();
        await new Promise((resolve) => setTimeout(resolve, 20));
        return { hidden: layer.summary.hidden, text: layer.summary.textContent };
        """,
    )
    assert shown == {"hidden": False, "text": "ui.labelerrors.failed"}
