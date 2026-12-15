import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_compare_draws_segmentation_versions_by_mask_map50_and_miou_in_both_languages():
    assert "SHAPE_TYPES.has(ctx.project.type) ? [] : [compare.element]" not in read_static(
        "js", "components", "version-list.js"
    )
    assert "if (!shapes) {  // two versions" not in read_static("js", "components", "version-card.js")
    panel = read_static("js", "components", "compare-panel.js")
    assert "mask_map50:" in panel and "miou:" in panel and "result.primary in MEASURES" in panel
    keys = {
        f"ui.models.compare.{name}"
        for name in ("intro_segmentation", "metric_mask_ap", "metric_miou", "blocked_masks", "few_masks")
    } | {"ui.reason.different_output", "ui.models.compare.sentence_miou", "ui.models.compare.short_regions"}
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert keys <= set(texts)
        for name in ("difference_masks", "difference_miou", "n_masks_note", "n_pixels_note"):
            assert f"ui.models.compare.{name}" in texts
    assert "{boxes}" not in texts["ui.models.compare.n_boxes_note"]


def test_versions_have_one_make_current_per_card_and_delete_in_a_menu_next_to_the_title():
    rows = read_static("js", "components", "version-list.js")
    card = read_static("js", "components", "version-card.js")
    assert 'class: "btn btn-secondary btn-sm", text: t("ui.models.versions.make_current")' not in rows
    assert 'label: t("ui.models.versions.make_current")' in rows and 'class: "versions-line"' in rows
    assert "createMenu(" in card and 'class: "btn btn-secondary", onclick: () => actions.remove' not in card


def test_only_classification_asks_for_the_report_of_dont_know_images():
    script = read_static("js", "components", "version-list.js")
    assert "ctx.project.type === CLASSIFICATION ? createUnknownPanel(" in script
    assert "isObjectType(ctx.project.type) ? null : createUnknownPanel" not in script
