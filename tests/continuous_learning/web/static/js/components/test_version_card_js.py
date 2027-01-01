# ruff: noqa: E501 (lines of JavaScript)
import json
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "version-card.js")
I18N = STATIC_DIR.parents[1] / "i18n"
ENGLISH = json.loads((I18N / "en.json").read_text(encoding="utf-8"))

# the English texts; `draw(card, options)` builds the card of a version in project p0001
SETUP = (
    """
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
localStorage.setItem("cl.project", "p0001");
const english = JSON.parse((await import("node:fs")).readFileSync("""
    + json.dumps(str(I18N / "en.json"))
    + """, "utf-8"));
globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(), json: async () => english });
await (await import("""
    + json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
    + """)).setLanguage("en", false);
const base = { number: 2, family: "f", type: "classification", approach: "memory", created: "2026-01-01", support: { n: 4, per_class: {} } };
const draw = (card, options = {}) => mod.drawVersionCard({ ...base, ...card }, {
  families: [], classes: [], isCurrent: false, canCompare: true, view: { open: false }, predicting: null,
  actions: { remove() {}, makeCurrent() {}, compare() {}, export() {} }, ...options,
});
const texts = (node, selector) => [...node.querySelectorAll(selector)].map((item) => item.textContent);
"""
)


def words(key: str, **params) -> str:
    """The English text of a key, with its parameters in place."""
    text = ENGLISH[key]
    for name, value in params.items():
        # an inline choice by a count, `{name:one form|other form}`
        text = re.sub(r"\{" + name + r":([^|}]*)\|([^}]*)\}", r"\1" if value == 1 else r"\2", text)
        text = text.replace("{" + name + "}", str(value))
    return text


def i18n(language: str) -> dict:
    """The texts of a language."""
    return json.loads((I18N / f"{language}.json").read_text(encoding="utf-8"))


@needs_node
def test_a_version_names_the_suggestions_that_are_left():
    expression = (
        "[suggestedLevels({boxes: 50, likely: 0, uncertain: 46}),"
        " suggestedLevels({boxes: 30, likely: 29, uncertain: 1}),"
        " suggestedLevels({n: 30, likely: 21, uncertain: 9, dont_know: 0})]"
    )
    rest, boxes, image = node_json(("components", "version-card.js"), "suggestedLevels", expression)
    assert rest == "ui.models.card.suggested_rest" and boxes == "ui.models.card.suggested"
    # a type of the whole image always names Don't know, as the review chips of Label do
    assert image == "ui.models.card.suggested_rest"


@needs_node
def test_export_is_offered_when_the_server_says_the_version_exports():
    """A kind the server never exports has no Export; one whose files are missing has it disabled with the reason."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const state = (card) => {
          const button = draw(card).querySelectorAll("button").find((item) => item.textContent === english["ui.models.export.button"]);
          return button ? [button.disabled, button.getAttribute("title")] : null;
        };
        return [state({ type: "detection", approach: "finetune", exportable: false }),
          state({ type: "detection", approach: "finetune", exportable: false, model_files_missing: true }),
          state({ type: "segmentation", output: "region_probs", approach: "memory", exportable: true }),
          state({ approach: "memory" })];
        """,
    )
    assert shown == [
        None,
        [True, ENGLISH["ui.models.versions.files_missing_help"]],
        [False, ENGLISH["ui.models.export.what"]],
        None,
    ]


@needs_node
def test_the_anomaly_version_card_links_to_the_normal_images_above_the_threshold_only_when_there_are_some():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const anomaly = { type: "anomaly", approach: "bank" };
        const link = (card) => draw(card).querySelector(".normal-above-link");
        const some = link({ ...anomaly, normal_above_threshold: ["a1", "a2"] });
        return [[some.getAttribute("href"), some.textContent], link({ ...anomaly, normal_above_threshold: [] }),
          link({ normal_above_threshold: ["a1"] }), mod.normalAboveLink({ type: "anomaly" })];
        """,
    )
    assert shown[0] == ["#/p/p0001/data?ids=a1,a2", words("ui.models.card.normal_above.other", count=2)]
    assert shown[1:] == [None, None, None]  # none listed, or not of the anomaly type


@needs_node
def test_the_suggestions_tile_of_a_version_card_says_what_it_counts():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const note = (card) => texts(draw(card), ".metric").find((text) => text.includes(english["ui.models.card.suggestions"]));
        return [note({ suggested: { n: 6, likely: 2, uncertain: 4, dont_know: 0 } }), note({})];
        """,
    )
    assert ENGLISH["ui.models.card.suggestions_help"] in shown[0]
    assert ENGLISH["ui.models.card.suggestions_help"] not in shown[1]  # nothing suggested yet


@needs_node
def test_a_version_without_the_list_of_its_training_images_says_so_on_its_card():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const examples = (card) => texts(draw(card), ".metric")[0];
        return [examples({ support_missing: null }), examples({ support_missing: 0 })];
        """,
    )
    assert ENGLISH["ui.models.card.examples_unknown"] in shown[0]
    assert ENGLISH["ui.models.card.examples_unknown"] not in shown[1]


@needs_node
def test_compare_is_offered_from_two_versions_and_pinning_the_current_one_says_what_it_keeps():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const compare = (canCompare) => [...draw({}, { canCompare }).querySelectorAll(".card-actions button")]
          .some((item) => item.textContent.includes(english["ui.models.compare.with"]));
        const pin = [...draw({}, { canCompare: false, isCurrent: true, pinned: false }).querySelectorAll(".card-actions button")]
          .find((item) => item.textContent.includes(english["ui.models.versions.pin_current"]));
        return [compare(false), compare(true), pin.getAttribute("title")];
        """,
    )
    assert shown[:2] == [False, True]  # one version: no button that can never be used
    assert shown[2] == ENGLISH["ui.models.versions.pin_current_help"].replace("{model}", "2")


@needs_node
def test_the_anomaly_type_lists_its_image_auroc_in_versions():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const auroc = { value: 0.91, low: 0.85, high: 0.96 };
        return [mod.referenceCell({ type: "anomaly", measure: { status: "measured", auroc, normal: 30, abnormal: 12 } }),
          mod.isAnomalyCard({ type: "anomaly" }), mod.isAnomalyCard({ type: "classification" })];
        """,
    )
    assert shown[0] == words(
        "ui.models.versions.measured_anomaly", value="0.91 (0.85–0.96)", normal=30, abnormal=12
    )
    assert shown[1:] == [True, False]


@needs_node
def test_the_version_card_names_the_way_it_learned_in_words():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const facts = (card) => texts(draw(card), ".facts dd");
        return [facts({ head: { head: "ridge" } }), facts({ approach: "finetune", head: { head: "ridge" } })];
        """,
    )
    assert shown[0][-1] == ENGLISH["ui.learn.head.ridge"]  # the explained name, never the bare "ridge"
    assert ENGLISH["ui.learn.head.ridge"] not in shown[1]


def test_the_train_and_version_words_explain_themselves_to_a_newcomer():
    # the text files and the family manifests: no runtime equivalent in Node
    for language in ("en", "pt"):
        texts = i18n(language)
        assert all(":" in texts[f"ui.learn.head.{head}"] for head in ("prototype", "ridge", "knn"))
        assert len(texts["ui.models.maturity.experimental"].split()) > 1
        assert "ackbone" not in texts["ui.models.group.dino.when"]
        assert "ackbone" not in texts["ui.models.group.clip.when"]
    families = STATIC_DIR.parents[1] / "ml" / "families"
    for folder in ("cls-finetune-dinov2", "cls-finetune-timm"):
        manifest = json.loads((families / folder / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["name"]["pt"].startswith("Fine-tuning")  # pt keeps fine-tuning in English


@needs_node
def test_the_anomaly_card_gives_the_shares_at_the_threshold_as_counts():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const measure = { status: "measured", n: 42, auroc: { value: 0.9, low: 0.8, high: 0.95 },
          at_threshold: { defects_found: { hits: 9, n: 12 }, normal_flagged: { hits: 3, n: 30 } } };
        return texts(draw({ type: "anomaly", measure }), ".anomaly-shares");
        """,
    )
    assert shown == [words("ui.models.card.anomaly_at_threshold", found=9, defects=12, flagged=3, normal=30)]


@needs_node
def test_a_measured_version_of_regions_says_the_miou_of_its_baseline():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const card = { type: "segmentation", output: "region_probs", measure: { status: "measured", output: "region_probs", n: { images: 10 }, miou: { value: 0.6, low: 0.5, high: 0.7 } } };
        const tiles = (baseline) => mod.measureTiles({ ...card, baseline }).textContent;
        return [tiles({ miou: { value: 0.25 } }), tiles(undefined)];
        """,
    )
    baseline = words("ui.models.measure.baseline_regions", value="0.25")
    assert shown[0].endswith(baseline) and baseline not in shown[1]


@needs_node
def test_an_anomaly_version_without_enough_data_says_how_many_images_each_side_needs():
    """The row said "Not enough data (35)", a bare count of the reserved images."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const card = { type: "anomaly", measure: { status: "not_enough_data", n: 35, normal: 30, abnormal: 5, floor: 10 } };
        return [mod.referenceCell(card), mod.referenceCell(card, false, true)];
        """,
    )
    assert shown[0] == words("ui.models.versions.not_enough_anomaly", normal=30, abnormal=5, floor=10)
    # the table gets a short line with the same counts and floor, the sentence stays in its tooltip
    assert shown[1] == words("ui.models.versions.not_enough_anomaly_short", normal=30, abnormal=5, floor=10)


@needs_node
def test_a_version_that_learned_from_every_image_kept_to_measure_says_so_in_its_row_and_card():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const card = { type: "detection", family: "det", measure: { status: "none", n: { images: 0 }, similar_to_example: 3 } };
        return [mod.referenceCell(card), mod.similarNote(card.measure)];
        """,
    )
    assert shown[1] is None  # the sentence of no measure already says it
    assert shown[0] == words("ui.models.versions.left_out.other", shown=3)


@needs_node
def test_a_version_that_follows_an_anomaly_version_says_so():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const source = (type) => texts(draw({ approach: "derived", source: { type, model: 1 } }), ".version-source");
        return [source("anomaly"), source("classification")];
        """,
    )
    assert shown == [
        [words("ui.models.versions.follows_anomaly", model=1)],
        [words("ui.models.versions.follows", model=1)],
    ]


@needs_node
def test_the_agreement_of_the_examples_is_a_percentage_named_by_what_it_counts():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        return texts(draw({ head: { head: "prototype", loo_accuracy: 0.75 } }), ".metric").find((text) => text.includes(english["ui.models.card.own_examples"]));
        """,
    )
    assert "75" in shown and "%" in shown and "0.75" not in shown
    names = {language: i18n(language)["ui.models.card.own_examples"] for language in ("en", "pt")}
    assert names == {"en": "Examples answered right by the others", "pt": "Exemplos acertados pelos outros"}


@needs_node
def test_the_current_version_says_when_the_labels_changed_since_it_learned():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const badge = (card, options) => texts(draw(card, options), ".badge-warn");
        return [badge({ data_changed: true }, { isCurrent: true }), badge({ data_changed: true }, { suggesting: 2 }),
          badge({ data_changed: true }, {}), badge({ data_changed: false }, { isCurrent: true })];
        """,
    )
    changed = [ENGLISH["ui.models.versions.data_changed"]]
    assert shown == [changed, changed, [], []]


@needs_node
def test_the_current_version_of_examples_or_of_anomaly_suggests_again_for_new_images():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const current = (card) => draw(card, { isCurrent: true });
        const parts = (node) => [texts(node, "button span"), texts(node, "p.muted")];
        return [parts(current({ artefact: { kind: "head" } })), parts(current({ type: "anomaly", artefact: { kind: "bank" } }))];
        """,
    )
    (head_buttons, head_notes), (bank_buttons, bank_notes) = shown
    assert ENGLISH["ui.models.predict.button"] in head_buttons
    assert ENGLISH["ui.models.predict.memory"] not in head_notes
    assert ENGLISH["ui.models.predict.button"] in bank_buttons
    assert ENGLISH["ui.models.predict.memory"] not in bank_notes


@needs_node
def test_a_fine_tune_without_a_likely_level_counts_its_checking_examples():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const card = { number: 12, type: "classification", approach: "finetune", support: { n: 80 }, split: { train: 64, validation: 16 },
          head: { likely: { status: "too_few_examples", min_support: 30 } }, likely_level: { target: null, level: null } };
        return mod.likelyUsedNote(card).textContent;
        """,
    )
    assert "(16 " in shown and "80" not in shown


@needs_node
def test_the_suggestions_tile_of_a_version_of_boxes_counts_images_and_says_the_boxes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tile = (card) => texts(draw(card), ".metric").find((text) => text.includes(english["ui.models.card.suggestions_images"]) || text.includes(english["ui.models.card.suggestions"]));
        return [tile({ type: "detection", suggested: { n: 6, boxes: 21, likely: 5, uncertain: 16 } }),
          tile({ type: "segmentation", suggested: { n: 2, masks: 3, likely: 1, uncertain: 2 } })];
        """,
    )
    assert "6" in shown[0] and "21 boxes on 6 images" in shown[0]
    assert "3 regions on 2 images" in shown[1]
    assert ENGLISH["ui.models.card.suggestions_images"] in shown[0]


@needs_node
def test_a_measured_multi_label_version_shows_its_plain_scores_and_does_not_fail_on_missing_intervals():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const card = { measure: { status: "measured", multi_label: true, n: 130, micro_f1: 0.94, macro_f1: 0.98,
          mean_ap: 0.97, subset_accuracy: 0.87, hamming_loss: 0.02 } };
        return [mod.measureTiles(card).textContent, mod.referenceCell(card)];
        """,
    )
    assert "0.94" in shown[0] and "Hamming" in shown[0] and "NaN" not in shown[0]
    assert shown[1] == words("ui.models.versions.measured_multi", value="0.94", n=130)


@needs_node
def test_a_version_of_boxes_or_masks_says_why_no_suggestion_can_be_likely():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const levels = (likely) => ({ levels: { likely } });
        const note = (card) => { const node = mod.likelyUsedNote({ number: 3, ...card }); return node === null ? null : node.textContent; };
        const few = { status: "too_few_examples", more_images: null, images_left: 0 };
        return [
          note({ type: "detection", ...levels(few) }),
          note({ type: "segmentation", ...levels({ status: "too_few_examples", more_images: 53, images_left: 42 }) }),
          note({ type: "segmentation", ...levels({ status: "calibrated", more_images: null, images_left: 0 }) }),
          note({ type: "segmentation" }),
        ];
        """,
    )
    what = " " + ENGLISH["ui.likely.what"]
    assert shown[0] == ENGLISH["ui.boxreview.likely.too_few"] + what
    assert shown[1] == ENGLISH["ui.maskreview.likely.more.other"].replace("{count}", "53") + what
    assert shown[2:] == [None, None]


def test_the_card_titles_of_runs_and_versions_are_h2_under_the_page_h1_and_their_labels_h3():
    folder = STATIC_DIR / "js" / "components"
    for name in ("run-list.js", "run-detail.js", "version-card.js"):
        code = (folder / name).read_text(encoding="utf-8")
        assert 'el("h3", { tabindex' not in code and 'el("h4"' not in code, name
    assert 'el("h2", { tabindex: "-1", class: "run-card-title"' in (folder / "run-list.js").read_text(
        encoding="utf-8"
    )
    assert ".run-title h2 {" in (STATIC_DIR / "css" / "models.css").read_text(encoding="utf-8")


@needs_node
def test_a_reference_cell_without_the_metric_name_keeps_the_value_and_n():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const range = { value: 0.91, low: 0.85, high: 0.96 };
        return [mod.referenceCell({ measure: { status: "measured", n: 40, macro_f1: range } }, false),
          mod.referenceCell({ type: "anomaly", measure: { status: "measured", auroc: range, normal: 30, abnormal: 12 } }, false)];
        """,
    )
    assert shown == [
        words("ui.models.versions.measured_bare", value="0.91 (0.85–0.96)", n=40),
        words("ui.models.versions.measured_anomaly_bare", value="0.91 (0.85–0.96)", normal=30, abnormal=12),
    ]


@needs_node
def test_the_checking_tile_of_a_fine_tune_names_the_measure_its_epochs_record():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tile = (type, key, value) => mod.checkingTile({ type, best_epoch: 3, history: [{ epoch: 3, [`val_${key}`]: value }], validation: { [key]: value, n: 14 } });
        return [tile("detection", "map50", 0.42), tile("classification", "macro_f1", 0.5)].map((node) => [node.querySelector(".metric-label").textContent, node.querySelector(".metric-value").textContent, node.querySelector(".metric-note").textContent]);
        """,
    )
    (box_label, box_value, box_note), (macro_label, macro_value, macro_note) = shown
    assert box_label == ENGLISH["ui.models.chart.box_map"] and box_value == "0.42"
    assert box_note == words("ui.models.card.validation_note_epoch", n=14, epoch=3)
    assert macro_label == ENGLISH["ui.models.chart.macro"] and macro_value == "0.50"
    assert macro_note == words("ui.models.card.validation_note", n=14, epoch=3)


@needs_node
def test_a_version_without_the_files_of_its_model_says_so_and_offers_neither_suggest_nor_export():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const node = draw({ artefact: { kind: "head" }, exportable: false, model_files_missing: true }, { isCurrent: true });
        const exported = node.querySelectorAll("button").find((item) => item.textContent === english["ui.models.export.button"]);
        return [texts(node, "button span"), texts(node, ".badge"), texts(node, "p.muted"), exported.disabled, exported.getAttribute("title")];
        """,
    )
    buttons, badges, notes, disabled, title = shown
    assert ENGLISH["ui.models.predict.button"] not in buttons
    assert ENGLISH["ui.models.versions.files_missing"] in badges
    assert ENGLISH["ui.models.versions.files_missing_help"] in notes
    assert disabled and title == ENGLISH["ui.models.versions.files_missing_help"]
