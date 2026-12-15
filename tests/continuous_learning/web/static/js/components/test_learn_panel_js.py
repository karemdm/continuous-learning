import json
import re

from tests.continuous_learning.web.page_helpers import (
    read_data_page,
    read_label_css,
    read_label_screen,
    read_static,
)

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_label_folds_the_model_banner_and_puts_the_answer_strip_under_the_image_on_a_phone():
    panel = read_static("js", "components", "learn-panel.js")
    fold = read_static("js", "components", "learn-fold.js")
    assert 'el("details", { class: "learn-fold"' in panel and "ui.learn.fold.details" in fold
    assert "fold: true" in read_label_screen()
    assert "ui.review.segment_short.review" in read_static("js", "components", "review-filter.js")
    css = read_label_css()
    phone = css[
        css.index("/* phones: a level chip shows its icon") : css.index(
            "/* the filter chips of the levels */"
        )
    ]
    assert "position: sticky; inset-block-end: calc(3.5rem" in phone  # the answers stay above the bottom bar
    assert ".label-stage-top > .label-current:has(.answer-buttons) { grid-row: 5;" in phone


def test_a_learning_that_was_queued_before_the_panel_was_drawn_is_followed_again():
    panel = read_static("js", "components", "learn-panel.js")
    assert "async function adopt(s)" in panel and "findActiveJob(s.projectId" in panel
    assert "item.params.learn_type === type" in panel  # the embedding that queues the learning counts too
    assert "adopt(s);" in panel and "await finish(s, ended);" in panel


def test_the_learn_panel_reads_the_models_state_when_it_is_created_so_the_button_is_right_on_opening():
    panel = read_static("js", "components", "learn-panel.js")
    assert "refresh(s);\n  adopt(s);\n  return {" in panel
    label = read_label_screen()
    assert "createLearnPanel(" in label  # Label relies on the panel's own first read


def test_the_learn_result_line_describes_the_current_version_not_the_newest():
    panel = read_static("js", "components", "learn-panel.js")
    assert "card.number === s.info?.current" in panel and "resultLine(shown)" in panel
    assert "resultLine(newest)" not in panel


def test_once_a_model_exists_the_learn_button_says_it_learns_again_and_which_version_it_makes():
    panel = read_static("js", "components", "learn-panel.js")
    assert 't("ui.learn.button_again", { model: newest.number + 1 })' in panel
    assert (
        "LEARN_AGAIN_FROM" not in panel
    )  # the line shows after the first version, not only after five examples
    texts_en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert texts_en["ui.learn.button_again"] == "Learn again (m{model})"
    assert "replaces the suggestions of the images nobody labeled" in texts_en["ui.learn.again.replaces"]
    assert "labels are never changed" in texts_en["ui.learn.again.replaces"].lower()
    assert "make m{next} current" in texts_en["ui.learn.again.keeps"]


def test_a_finished_learning_links_to_its_version_and_models_opens_it_in_versions():
    panel = read_static("js", "components", "learn-panel.js")
    assert 'actionLabel: t("ui.learn.see_version"' in panel and "s.onOpenVersion(number)" in panel
    assert 'writeSetting(`models_tab_${s.projectId}`, "versions")' in panel
    assert "onOpenVersion: (number) => ctx.openVersion(number)" in read_static(
        "js", "components", "train-panel.js"
    )


def test_the_learn_panel_checks_the_kind_before_it_calls_the_models_route():
    panel = read_static("js", "components", "learn-panel.js")
    check = panel.index("learnsKind(answer.families, type)")
    assert check < panel.index("${base}/models"), "the models route must come after the family check"
    assert "learnable === false" in panel and "ui.learn.reason.later" in panel
    assert "button.disabled = later || s.running !== null" in panel


def test_the_header_learn_button_gives_the_reason_as_title_and_description():
    panel = read_static("js", "components", "learn-panel.js")
    assert 's.button.setAttribute("aria-describedby", s.reason.id);' in panel
    assert "button.title = [why || (newest" in panel and "ui.learn.help" in panel
    assert 'const why = later ? t("ui.learn.reason.later")' in panel


def test_data_opens_with_its_header_compacted_and_the_version_box_closed():
    """The header of Data took rows above the images: version box open, filters on two rows (#1358)."""
    panel = read_static("js", "components", "learn-panel.js")
    assert "s.folded.open = fresh && s.openFold;" in read_static("js", "components", "learn-fold.js")
    assert "openFold: false," in read_static("js", "components", "data", "data-build.js")
    css = read_static("css", "data.css")
    # the counts share the line of the title; the reason of a disabled button is one line, whole in a tooltip
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert '<header class="page-head page-head-actions data-head">' in page
    assert '<div class="data-title">' in page
    assert "reason.title = reason.textContent = why || missing;" in panel
    # from 1100 px the filters, Select all and the count share one row
    wide = css[css.index("@media (min-width: 1100px) {\n  .library-controls") :].split("\n}\n")[0]
    assert ".library-controls { display: contents; }" in wide
    assert ".library-controls > .data-row-filters { flex: 1 1 0;" in wide
    # "No image is kept to measure" is one line that can be closed, remembered per project and type
    bar = read_static("js", "components", "reference-bar.js")
    assert "reference_none_closed_${projectId}_${type}" in bar and "(none && closed)" in bar


def test_data_sends_a_project_of_objects_to_train_instead_of_asking_for_a_learning():
    """Boxes, polygons and masks learn in Models > Train; asking for a learning there failed (#1289)."""
    panel = read_static("js", "components", "learn-panel.js")
    data = read_data_page()
    act = panel.split("function act(s) {")[1].split("\n}")[0]
    assert "if (!s.toTrain) {" in act and "openTrain(s.projectId);" in act and "start(s, false);" in act
    assert "onclick: () => act(s) }" in panel and "onLearnOnce: () => act(s) }" in panel
    train = read_static("js", "components", "learn-train.js")
    assert 'writeSetting(`models_tab_${projectId}`, "train")' in train
    assert "toTrain: isObjectType(project.type)" in data
    assert "line.textContent = shown && !s.compact && !s.toTrain" in panel
    assert "button.title = t(`${trainKey(s.type)}.help`);" in panel
    assert 'SHAPE_TYPES.has(type) ? "ui.learn.to_train_shapes" : "ui.learn.to_train"' in train


def test_the_failure_of_a_learning_can_be_closed():
    """The failure has a Close button and goes when the next learning starts (#1289)."""
    panel = read_static("js", "components", "learn-panel.js")
    failure = panel.split("function paintFailure(s) {")[1].split("\n}")[0]
    assert 'onclick: () => dismissFailure(s) }, icon("close")' in failure
    dismiss = panel.split("function dismissFailure(s) {")[1]
    assert 'Object.assign(s, { failure: null, failureCode: "" });' in dismiss


def test_the_learn_line_names_the_measure_of_segmentation_models():
    learn = read_static("js", "components", "learn-panel.js")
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
    learn = read_static("js", "components", "learn-panel.js")
    assert (
        'card.head?.head ?? (card.family in NAMES ? card.family : "bank")' in learn
        and "ui.learn.result.measured_auroc" in learn
    )
    card = read_static("js", "components", "version-card.js")
    assert "if (measure.auroc) {" in card and 'part(t("ui.models.compare.auroc"), "auroc")' in card
    panel = read_static("js", "components", "compare-panel.js")
    assert 'anomaly: "ui.models.compare.intro_anomaly"' in panel


def test_the_learn_button_of_the_anomaly_type_counts_its_normal_images():
    panel = read_static("js", "components", "learn-panel.js")
    assert 's.type === "anomaly" && state' in panel
    assert "item.reserved === true" in panel
    assert "state.per_class[s.normalId]" in panel
    assert 't("ui.learn.button_normal", { count, shown: formatNumber(count) })' in panel
    assert 't("ui.learn.button_again_normal"' in panel
    assert "learnLabel(s, newest, state)" in panel


def test_a_family_that_works_from_sentences_learns_without_a_count_of_images():
    panel = read_static("js", "components", "learn-panel.js")
    assert "count === 0 && state.min_classes === 0" in panel
    assert 't("ui.learn.button_prompts")' in panel and 't("ui.learn.button_again_prompts"' in panel
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        assert "{count}" not in words["ui.learn.button_prompts"]
        assert "{model}" in words["ui.learn.button_again_prompts"]


def test_the_result_of_an_anomaly_version_names_what_its_family_keeps():
    panel = read_static("js", "components", "learn-panel.js")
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
    """Issue #806: a version without a head said "prototype"; it is the bank of Normal patches."""
    panel = read_static("js", "components", "learn-panel.js")
    text = panel[panel.index("export function learnedText(card) {") :]
    assert "headName(card)" in text[: text.index("\n}\n")]
    named = panel[panel.index("export function headName(card) {") :]
    assert "NAMES[headKind(card)]" in named[: named.index("\n}\n")]
    assert "card.head?.head] ??" not in panel


def test_the_download_consent_dialog_says_how_big_the_download_is():
    """Weights and examples both show the size, in both languages, with no hardware or timing word (#1143)."""
    panel = read_static("js", "components", "learn-panel.js")
    assert "params.bytes > 0" in panel and 'text("size", { size: formatSize(params.bytes) })' in panel
    assert "export function formatSize(bytes)" in read_static("js", "shell", "format.js")
    for lang in ("pt", "en"):
        for area in ("learn", "example"):
            text = texts(lang)[f"ui.{area}.consent.size"]
            assert "{size}" in text and not re.search(r"GPU|CPU|second|segundo|minut|hour|hora", text)


def test_the_reason_learn_is_off_names_the_normal_images_the_chosen_family_needs():
    panel = read_static("js", "components", "learn-panel.js")
    assert "minimum: formatNumber(state.min_classes)" in panel and "count: state.needed" in panel
    for language in ("en", "pt"):
        words = texts(language)
        assert (
            "ui.learn.reason.need_normal" not in words
        )  # the old sentence said 1, whatever the family needs
        assert all("{minimum}" in words[f"ui.learn.reason.need_normal.{form}"] for form in ("one", "other"))
    assert texts("en")["ui.learn.reason.need_normal.other"].startswith("Label {shown} more images as Normal")
