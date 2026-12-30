# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json, read_static

from continuous_learning.core.errors import texts

MODULE = ("components", "learn-texts.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
CARD_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "version-card.js").as_uri())
WORDS = json.dumps(
    {
        key: text
        for key, text in texts("en").items()
        if key.startswith(("ui.learn.", "ui.models.compare.auroc", "ui.activity."))
    }
)
FAMILIES = ("ano-padim", "ano-efficientad", "ano-winclip", "ano-dinomaly", "ano-musc", "ano-embedding")

SETUP = (
    "globalThis.fetch = async () => ({ ok: true, json: async () => ("
    + WORDS
    + ") });\nawait (await import("
    + I18N_URL
    + """)).setLanguage("en", false);
const range = (value) => ({ value, low: value - 0.05, high: value + 0.05 });
const card = (extra) => ({ number: 3, support: { n: 12 }, head: { head: "knn" }, ...extra });
"""
)


def words(language):
    return json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))


@needs_node
def test_once_a_model_exists_the_learn_button_says_it_learns_again_and_the_hint_names_the_version():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = { type: "classification" };
        return [mod.learnLabel(s, null), mod.learnLabel(s, { number: 2 }), mod.againText(2, 5, null, 2), mod.againText(2, 0, 1, 1),
          mod.learnLabel(s, { number: 2 }, { new_since_last: 5 }),
          mod.learnLabel(s, null, { per_class: { a: 1 }, support: 1 }), mod.learnLabel(s, null, { per_class: { a: 10, b: 20 }, support: 30 }),
          mod.learnLabel(s, null, { per_class: { a: 13, b: 14, c: 14 }, support: 30 }), mod.againText(2, 0, 2, 2), mod.againText(2, 0, null, null)];
        """,
    )
    assert shown[:2] == ["Learn from examples", "Learn again"]
    assert shown[4] == "Learn again · 5 new"
    assert shown[5:8] == [
        "Learn from 1 example",
        "Learn from 30 examples",
        "Learn from 30 examples",
    ]  # the labeled images it learns from: an image of several classes counts once
    assert shown[2].startswith(
        "5 new examples since m2. Learning again creates m3 and replaces the suggestions"
    )
    assert shown[3].startswith("No new examples since m2.") and "make m3 current" in shown[3]
    assert "labels are never changed" in shown[2].lower()
    assert "stay from m2 until you make m3 current" in shown[8]  # the newest is current: it keeps them
    assert "replaces" not in shown[9] and "creates m3." in shown[9]  # no suggestions yet: nothing to replace


@needs_node
def test_the_folded_result_line_does_not_name_the_version_its_summary_already_names():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const measure = { status: "none", n: 0 };
        return [mod.resultLine(card({ measure })), mod.resultLine(card({ measure }), true)];
        """,
    )
    assert shown[0].startswith("Version m3: learned from 12 examples")
    assert shown[1].startswith("Learned from 12 examples") and "m3" not in shown[1]


@needs_node
def test_the_learn_line_starts_with_a_plain_summary_before_the_numbers():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const measure = { status: "measured", n: 130, accuracy: { value: 0.977, low: 0.93, high: 0.99 }, macro_f1: range(0.97) };
        return [
          mod.resultLine({ ...card({ measure }), suggested: { n: 0 } }, true),
          mod.resultLine({ ...card({ measure }), suggested: { n: 5 } }, true),
          mod.resultLine(card({ measure: { status: "measured", n: 30, miou: range(0.6) } }), true),
        ];
        """,
    )
    english = texts("en")
    assert shown[0].startswith(
        "It got 127 of 130 images kept to measure right. " + english["ui.learn.result.no_suggestion"]
    )
    assert shown[1].startswith("It got 127 of 130 images kept to measure right. Learned from")
    assert shown[2].startswith("Learned from")  # no plain count without an accuracy


@needs_node
def test_the_learn_line_names_the_measure_of_segmentation_models():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        return [
          mod.resultLine(card({ measure: { status: "measured", n: { images: 40 }, map50: range(0.5) } })),
          mod.resultLine(card({ measure: { status: "measured", n: 30, miou: range(0.6) } })),
        ];
        """,
    )
    assert "measured on 40 images kept to measure: mask mAP50 0.50" in shown[0]
    assert "measured on 30 images kept to measure: mIoU 0.60" in shown[1]
    pt = words("pt")
    assert "mAP50" in pt["ui.learn.result.measured_mask_map"]
    assert "mIoU" in words("en")["ui.learn.result.measured_miou"]


@needs_node
def test_an_anomaly_version_shows_its_image_auroc_in_the_card_and_the_learn_line():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const measure = { status: "measured", n: 20, auroc: range(0.9) };
        const versions = await import("""
        + CARD_URL
        + """);
        const tiles = versions.measureTiles({ family: "ano-padim", measure });
        return [mod.resultLine({ number: 1, support: { n: 8 }, family: "ano-padim", measure }),
          [...tiles.querySelectorAll(".metric-label")].map((node) => node.textContent)];
        """,
    )
    assert shown[0].startswith("Version m1: learned from 8 examples (distribution of the Normal images)")
    assert "image AUROC 0.90" in shown[0]
    assert shown[1] == [texts("en")["ui.models.compare.auroc"]]


def test_the_compare_panel_has_its_own_intro_for_the_anomaly_type():
    assert 'anomaly: "ui.models.compare.intro_anomaly"' in read_static("js", "components", "compare-panel.js")


@needs_node
def test_a_family_that_works_from_sentences_learns_without_a_count_of_images():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = { type: "anomaly", normalId: "n" };
        const prompts = { per_class: {}, min_classes: 0 };
        const counted = { per_class: { n: 4 }, min_classes: 1 };
        return [mod.learnLabel(s, null, prompts), mod.learnLabel(s, { number: 1 }, prompts), mod.learnLabel(s, null, counted)];
        """,
    )
    assert shown == [
        "Learn from the sentences",
        "Learn again from the sentences alone",
        "Learn from 4 Normal images",
    ]
    for language in ("en", "pt"):
        assert "{count}" not in words(language)["ui.learn.button_prompts"]
        assert "{model}" not in words(language)["ui.learn.button_again"]  # the button never names a version


@needs_node
def test_the_result_of_an_anomaly_version_names_what_its_family_keeps():
    shown = dom_run(
        MODULE,
        SETUP + "return " + json.dumps(FAMILIES) + ".map((family) => mod.headName({ family }));",
    )
    english = texts("en")
    assert shown == [english[f"ui.learn.head.{family.removeprefix('ano-')}"] for family in FAMILIES]
    for language in ("en", "pt"):
        assert all(words(language)[f"ui.learn.head.{family.removeprefix('ano-')}"] for family in FAMILIES)


@needs_node
def test_an_anomaly_version_is_named_by_its_bank_in_the_train_panel():
    """A version without a head is the bank of Normal patches, not a prototype."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        return [mod.learnedText({ number: 2, support: { n: 9 }, family: "ano-patchcore" }),
          mod.learnedText(card({ approach: "finetune" })), mod.headName(card({}))];
        """,
    )
    assert shown == [
        "m2 learned from 9 examples (Normal patch bank).",
        "m3 learned from 12 examples (fine-tuning).",
        "k-NN: the most similar examples",
    ]


@needs_node
def test_a_multi_label_version_is_named_by_its_sigmoid_head_not_by_the_anomaly_bank():
    shown = dom_run(
        MODULE,
        SETUP + "return mod.headName({ family: 'cls-memory-dinov2', head: { kind: 'sigmoid' } });",
    )
    assert shown == texts("en")["ui.learn.head.sigmoid"]
    assert words("pt")["ui.learn.head.sigmoid"]


@needs_node
def test_the_reason_learn_is_off_for_want_of_examples_names_the_classes_that_are_short():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const counts = { per_class: { a: 15, b: 0 }, class_names: { a: "Rose", b: "Daisy" }, min_per_class: 2, min_classes: 2 };
        return [mod.shortText(counts), mod.shortText({ ...counts, per_class: { a: 15, b: 1, c: 0 }, class_names: { b: "Tulip", c: "Daisy" } }),
          mod.shortText({ ...counts, per_class: { a: 15 } }), mod.shortText({ ...counts, per_class: {} })];
        """,
    )
    assert shown == [
        "Needs at least 2 classes with 2 examples each. Still short of examples: Daisy.",
        "Needs at least 2 classes with 2 examples each. Still short of examples: Tulip and Daisy.",
        "Needs at least 2 classes with 2 examples each. Add another class.",
        "Needs at least 2 classes with 2 examples each. Add at least 2 classes.",
    ]


@needs_node
def test_the_reason_leaves_the_short_classes_to_a_line_that_names_them():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const counts = { per_class: { a: 15, b: 0 }, class_names: { a: "Rose", b: "Daisy" }, min_per_class: 2, min_classes: 2 };
        return [mod.shortText(counts, false), mod.shortText({ ...counts, per_class: { a: 15 } }, false)];
        """,
    )
    assert shown == [
        "Needs at least 2 classes with 2 examples each.",
        "Needs at least 2 classes with 2 examples each. Add another class.",
    ]


@needs_node
def test_the_reason_learn_is_off_names_the_normal_images_the_chosen_family_needs_above_the_suggestions_minimum():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        return [mod.missingText({ reason: "need_normal", needed: 3, min_classes: 16 }), mod.missingText({ reason: "other", needed: 1 }),
          mod.missingText({ reason: "need_normal", needed: 1, min_classes: 1 }),
          mod.missingText({ reason: "need_normal_for_suggestions", needed: 4, min_classes: 1 })];
        """,
    )
    # below the Normal images of the suggestions, the one number named is the one of the goal line (5)
    assert shown == [
        "Label 3 more images as Normal to learn: this model needs at least 16.",
        "",
        "Label images as Normal to learn: the suggestions need 5 Normal images.",
        "Learning works now but suggests nothing yet: the suggestions need 5 Normal images, 4 more to label.",
    ]
    for language in ("en", "pt"):
        language_words = texts(language)
        assert "ui.learn.reason.need_normal" not in language_words
        assert all(
            "{minimum}" in language_words[f"ui.learn.reason.need_normal.{form}"] for form in ("one", "other")
        )


@needs_node
def test_a_training_by_steps_says_its_step_and_the_time_left_once_its_pace_is_known():
    expression = (
        "[stepsText({done: 31, total: 2000}, {at: 0, done: 31}, 60000),"
        " stepsText({done: 41, total: 2000}, {at: 0, done: 31}, 60000),"
        " stepsText({done: 41, total: 2000}, {at: 0, done: 31}, 2000)]"
    )
    first, paced, early = node_json(MODULE, "stepsText", expression)
    assert first == early == "ui.learn.progress_steps"
    assert paced == "ui.learn.progress_steps_left"


@needs_node
def test_the_learn_step_says_the_model_loads_once_its_weights_are_in():
    job = "{{state: 'running', kind: 'learn_and_suggest', progress: {{done: {done}, total: 10, unit: 'bytes'}}}}"
    expression = f"[phaseKey({job.format(done=4)}), phaseKey({job.format(done=10)})]"
    assert node_json(MODULE, "phaseKey", expression) == ["ui.learn.phase.download", "ui.learn.phase.loading"]
    for language in ("pt", "en"):
        assert texts(language)["ui.learn.phase.loading"] and texts(language)["ui.learn.download.megabytes"]


@needs_node
def test_the_learn_step_says_the_model_loads_before_the_worker_names_its_own_step():
    job = "{state: 'running', kind: 'learn_and_suggest', progress: {done: 0, total: 0, phase: 'load'}}"
    assert node_json(MODULE, "phaseKey", f"phaseKey({job})") == "ui.learn.phase.loading"
    for language in ("pt", "en"):
        assert texts(language)["ui.activity.phase.load"] == texts(language)["ui.learn.phase.loading"]


@needs_node
def test_a_queued_learn_step_says_how_many_jobs_run_before_it():
    queued = "{state: 'queued', kind: 'learn_and_suggest', ahead: 2}"
    expression = (
        f"[phaseText({queued}), phaseText({{state: 'queued', ahead: 0}}), "
        "phaseText({state: 'running', kind: 'learn_and_suggest', ahead: 3, progress: {}})]"
    )
    shown = node_json(MODULE, "phaseText", expression)
    assert shown[0] == "ui.learn.phase.queued_ahead" and shown[1] == "ui.learn.phase.queued"
    assert shown[2] != "ui.learn.phase.queued_ahead"
    for language in ("pt", "en"):
        assert "{count}" in texts(language)["ui.learn.phase.queued_ahead"]


@needs_node
def test_the_result_of_a_multi_label_version_names_its_micro_and_macro_f1():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        return mod.resultLine({ number: 1, support: { n: 8 }, family: "f", head: { kind: "sigmoid" },
          measure: { status: "measured", multi_label: true, n: 130, micro_f1: 0.94, macro_f1: 0.98 } });
        """,
    )
    assert "micro-F1 0.94, macro-F1 0.98" in shown and "130 images" in shown


@needs_node
def test_the_learn_button_in_portuguese_agrees_with_the_count_of_new_examples():
    pt = json.dumps({key: text for key, text in texts("pt").items() if key.startswith("ui.learn.")})
    setup = (
        "globalThis.fetch = async () => ({ ok: true, json: async () => ("
        + pt
        + ") });\nawait (await import("
        + I18N_URL
        + ')).setLanguage("pt", false);\n'
    )
    shown = dom_run(
        MODULE,
        setup
        + """
        const s = { type: "classification" };
        return [1, 2, 1500].map((n) => mod.learnLabel(s, { number: 2 }, { new_since_last: n }));
        """,
    )
    assert shown == [
        "Aprender de novo · 1 novo",
        "Aprender de novo · 2 novos",
        "Aprender de novo · 1.500 novos",
    ]


@needs_node
def test_a_running_learning_is_titled_with_the_name_and_step_activity_gives_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const job = (phase) => ({ kind: "ml_train", state: "running", params: { family: "det-matching-ntt" }, progress: { done: 9, total: 31, phase } });
        return [mod.phaseText(job("embeddings")), mod.phaseText(job("masks")), mod.phaseText({ state: "running", progress: { phase: "load" } })];
        """,
    )
    assert shown == [
        "Learning · Reading the training examples",
        "Learning · Matching against the examples",
        "Loading the model",
    ]
