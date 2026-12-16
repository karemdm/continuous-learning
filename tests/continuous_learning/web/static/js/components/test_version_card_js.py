import json

import pytest
from tests.continuous_learning.web.page_helpers import (
    EXPORTING,
    EXPORTING_HEAD,
    MATCHING,
    NOT_EXPORTING,
    REGIONS,
    WEIGHTS,
    needs_node,
    node_json,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR


def test_the_anomaly_version_card_links_to_the_normal_images_above_the_threshold_only_when_there_are_some():
    card = read_static("js", "components", "version-card.js")
    assert "export function normalAboveLink(card)" in card and "card.normal_above_threshold" in card
    assert 'sectionHref("data", null, null, { [IDS_KEY]:' in card and "ids.length === 0" in card
    assert "isAnomalyCard(card)" in card and "normalAboveLink(card)," in card
    assert "ui.models.card.normal_above" in card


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


def test_the_suggestions_tile_of_a_version_card_says_what_it_counts():
    # Models said "Suggestions made 60" while Overview and Label said 0
    card = read_static("js", "components", "version-card.js")
    assert '"ui.models.card.suggestions_help"' in card
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.models.card.suggestions_help"]


def test_the_card_of_a_version_asks_its_family_whether_it_exports():
    card = read_static("js", "components", "version-card.js")
    assert "if (exportable(card, family)) {" in card
    assert 'family?.operations?.export?.where === "worker"' in card


@needs_node
@pytest.mark.parametrize(
    ("card", "family", "offered"),
    [
        (f"{{{REGIONS}, approach: 'finetune', {WEIGHTS}}}", EXPORTING, True),
        (
            f"{{{REGIONS}, approach: 'memory', artefact: {{kind: 'head', files: ['h.npz']}}}}",
            EXPORTING_HEAD,
            True,
        ),
        (f"{{{REGIONS}, approach: 'finetune', {WEIGHTS}}}", NOT_EXPORTING, False),
        (f"{{{REGIONS}, approach: 'finetune', {WEIGHTS}}}", "null", False),
        (f"{{{REGIONS}, approach: 'finetune', artefact: {{kind: 'weights', files: []}}}}", EXPORTING, False),
        (
            f"{{{REGIONS}, approach: 'matching', artefact: {{kind: 'bank', files: ['b.npz']}}}}",
            MATCHING,
            False,
        ),
        (
            f"{{type: 'segmentation', output: 'instance_masks', approach: 'finetune', {WEIGHTS}}}",
            NOT_EXPORTING,
            False,
        ),
        (
            f"{{type: 'segmentation', output: 'instance_masks', approach: 'matching', {WEIGHTS}}}",
            MATCHING,
            False,
        ),
        ("{type: 'detection', approach: 'finetune'}", "null", True),
        ("{type: 'classification', approach: 'memory', artefact: {kind: 'head'}}", "null", True),
        (
            f"{{type: 'segmentation', output: 'instance_masks', approach: 'finetune', {WEIGHTS}}}",
            EXPORTING,
            True,
        ),
        (
            "{type: 'segmentation', output: 'instance_masks', approach: 'finetune', "
            "artefact: {kind: 'weights'}}",
            EXPORTING,
            False,
        ),
        (
            f"{{type: 'segmentation', output: 'instance_masks', approach: 'memory', {WEIGHTS}}}",
            EXPORTING_HEAD,
            False,
        ),
    ],
    ids=[
        "fine-tuned-regions",
        "dense-head",
        "fine-tuned-without-export",
        "family-gone",
        "without-weights",
        "regions-by-example",
        "fine-tuned-objects",
        "objects-by-example",
        "detector",
        "memory-classes",
        "fine-tuned-objects-exporting",
        "fine-tuned-objects-without-weights",
        "objects-with-a-head",
    ],
)
def test_export_is_offered_where_the_server_exports(card, family, offered):
    """Fine-tuned U-Net, RF-DETR and Mask R-CNN versions offer Export; those that find by example do not."""
    assert (
        node_json(("components", "version-card.js"), "exportable", f"exportable({card}, {family})") is offered
    )


def test_a_version_without_the_list_of_its_training_images_says_so_on_its_card():
    card = read_static("js", "components", "version-card.js")
    assert "card.support_missing === null" in card and "ui.models.card.examples_unknown" in card


def test_compare_with_is_disabled_with_its_reason_until_there_are_two_versions():
    card = read_static("js", "components", "version-card.js")
    assert "disabled: !canCompare" in card and "ui.models.compare.needs_two" in card
    assert '"aria-describedby": canCompare ? null : reasonId' in card
    assert "canCompare: cards.length >= 2" in read_static("js", "components", "version-list.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "ui.models.compare.needs_two" in texts


def test_the_anomaly_type_learns_with_learn_and_lists_its_image_auroc_in_versions():
    card = read_static("js", "components", "version-card.js")
    assert 'return card.type === "anomaly";' in card
    assert 'if (status === "measured" && isAnomalyCard(card)) {' in card
    assert "rangeText(measure.auroc)" in card
    listing = read_static("js", "components", "version-list.js")
    assert "ui.models.versions.col_reference_anomaly" in listing
    assert "ui.models.versions.measured_anomaly" in card


def test_the_train_and_version_words_explain_themselves_to_a_newcomer():
    # "ridge", "Proven", "M parameters" and "self-supervised backbones" were never explained
    for name in ("version-card.js", "run-list.js"):
        script = read_static("js", "components", name)
        assert 'rows.push([t("ui.models.card.head"), headName(card)]);' in script, name
        assert "card.head.head]" not in script, name
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        assert all(":" in words[f"ui.learn.head.{head}"] for head in ("prototype", "ridge", "knn"))
        assert len(words["ui.models.maturity.experimental"].split()) > 1
        assert "ackbone" not in words["ui.models.group.dino.when"]
        assert "ackbone" not in words["ui.models.group.clip.when"]
    families = STATIC_DIR.parents[1] / "ml" / "families"
    for folder in ("cls-finetune-dinov2", "cls-finetune-timm"):
        manifest = json.loads((families / folder / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["name"]["pt"].startswith("Fine-tuning")  # pt keeps fine-tuning in English


def test_the_anomaly_card_gives_the_shares_at_the_threshold_as_counts():
    card = read_static("js", "components", "version-card.js")
    assert "measure.at_threshold" in card
    assert '"ui.models.card.anomaly_at_threshold"' in card
    assert "shares.defects_found.hits" in card and "shares.normal_flagged.n" in card


def test_a_measured_version_of_regions_says_the_miou_of_its_baseline():
    card = read_static("js", "components", "version-card.js")
    assert "withBaseline(shapeMeasureTiles(" in card and "card.baseline?.miou" in card
    assert "ui.models.measure.baseline_regions" in card


def test_an_anomaly_version_without_enough_data_says_how_many_images_each_side_needs():
    """The row said "Not enough data (35)", a bare count of the reserved images."""
    card = read_static("js", "components", "version-card.js")
    cell = card[card.index("export function referenceCell(card) {") :]
    cell = cell[: cell.index("\n}\n")]
    assert 'status === "not_enough_data" && isAnomalyCard(card)' in cell
    assert "ui.models.versions.not_enough_anomaly" in cell and "floor: formatNumber(measure.floor" in cell


def test_a_version_that_follows_an_anomaly_version_says_so():
    card = read_static("js", "components", "version-card.js")
    assert 'card.source.type === "anomaly" ? "ui.models.versions.follows_anomaly"' in card
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        assert "{model}" in words["ui.models.versions.follows_anomaly"]


def test_the_agreement_of_the_examples_is_a_percentage_named_by_what_it_counts():
    card = read_static("js", "components", "version-card.js")
    assert "formatPercent(card.head.loo_accuracy)" in card
    assert "formatDecimal(card.head.loo_accuracy)" not in card
    names = {}
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        names[language] = texts["ui.models.card.own_examples"]
    assert names == {"en": "Examples answered right by the others", "pt": "Exemplos acertados pelos outros"}


def test_the_current_version_says_when_the_labels_changed_since_it_learned():
    card = read_static("js", "components", "version-card.js")
    assert '(isCurrent || suggesting === card.number) && card.data_changed === true ? el("span"' in card
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.models.versions.data_changed"] and texts["ui.models.versions.data_changed_help"]
