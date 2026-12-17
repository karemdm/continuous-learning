import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_once_a_model_exists_the_learn_button_says_it_learns_again_and_which_version_it_makes():
    panel = read_static("js", "components", "learn-texts.js")
    assert 't("ui.learn.button_again", { model: newest.number + 1 })' in panel
    assert (
        "LEARN_AGAIN_FROM" not in panel
    )  # the line shows after the first version, not only after five examples
    texts_en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert texts_en["ui.learn.button_again"] == "Learn again (m{model})"
    assert "replaces the suggestions of the images nobody labeled" in texts_en["ui.learn.again.replaces"]
    assert "labels are never changed" in texts_en["ui.learn.again.replaces"].lower()
    assert "make m{next} current" in texts_en["ui.learn.again.keeps"]


def test_the_learn_line_names_the_measure_of_segmentation_models():
    learn = read_static("js", "components", "learn-texts.js")
    assert 'map50: "ui.learn.result.measured_mask_map"' in learn
    assert 'miou: "ui.learn.result.measured_miou"' in learn
    assert 'typeof measure.n === "object" ? measure.n.images : measure.n' in learn
    texts = {
        lang: json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in ("pt", "en")
    }
    assert "mAP50" in texts["pt"]["ui.learn.result.measured_mask_map"]
    assert "mIoU" in texts["en"]["ui.learn.result.measured_miou"]


def test_an_anomaly_version_shows_its_image_auroc_in_the_card_the_learn_line_and_compare():
    learn = read_static("js", "components", "learn-texts.js")
    assert (
        'card.head?.head ?? (card.family in NAMES ? card.family : "bank")' in learn
        and "ui.learn.result.measured_auroc" in learn
    )
    card = read_static("js", "components", "version-card.js")
    assert "if (measure.auroc) {" in card and 'part(t("ui.models.compare.auroc"), "auroc")' in card
    panel = read_static("js", "components", "compare-panel.js")
    assert 'anomaly: "ui.models.compare.intro_anomaly"' in panel


def test_a_family_that_works_from_sentences_learns_without_a_count_of_images():
    panel = read_static("js", "components", "learn-texts.js")
    assert "count === 0 && state.min_classes === 0" in panel
    assert 't("ui.learn.button_prompts")' in panel and 't("ui.learn.button_again_prompts"' in panel
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        assert "{count}" not in words["ui.learn.button_prompts"]
        assert "{model}" in words["ui.learn.button_again_prompts"]


def test_the_result_of_an_anomaly_version_names_what_its_family_keeps():
    panel = read_static("js", "components", "learn-texts.js")
    assert "card.family in NAMES ? card.family" in panel
    for family in (
        "ano-padim",
        "ano-efficientad",
        "ano-winclip",
        "ano-dinomaly",
        "ano-musc",
        "ano-embedding",
    ):
        assert f'"{family}": "ui.learn.head.{family.removeprefix("ano-")}"' in panel
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for family in (
            "ano-padim",
            "ano-efficientad",
            "ano-winclip",
            "ano-dinomaly",
            "ano-musc",
            "ano-embedding",
        ):
            assert words[f"ui.learn.head.{family.removeprefix('ano-')}"]


def test_an_anomaly_version_is_named_by_its_bank_in_the_train_panel():
    """A version without a head said "prototype"; it is the bank of Normal patches."""
    panel = read_static("js", "components", "learn-texts.js")
    text = panel[panel.index("export function learnedText(card) {") :]
    assert "headName(card)" in text[: text.index("\n}\n")]
    named = panel[panel.index("export function headName(card) {") :]
    assert "NAMES[headKind(card)]" in named[: named.index("\n}\n")]
    assert "card.head?.head] ??" not in panel


def test_the_reason_learn_is_off_names_the_normal_images_the_chosen_family_needs():
    panel = read_static("js", "components", "learn-texts.js")
    assert "minimum: formatNumber(state.min_classes)" in panel and "count: state.needed" in panel
    for language in ("en", "pt"):
        words = texts(language)
        assert (
            "ui.learn.reason.need_normal" not in words
        )  # the old sentence said 1, whatever the family needs
        assert all("{minimum}" in words[f"ui.learn.reason.need_normal.{form}"] for form in ("one", "other"))
    assert texts("en")["ui.learn.reason.need_normal.other"].startswith("Label {shown} more images as Normal")
