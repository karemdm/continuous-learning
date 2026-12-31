import json
import re

from tests.continuous_learning.web.page_helpers import read_label_css, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_a_phone_turns_each_version_into_a_labelled_card_and_the_desktop_table_stays():
    css = read_static("css", "models.css")
    desktop_rule = ".versions-table { max-block-size: none; }"
    phone_media = "@media (max-width: 767px) {"
    desktop = css[: css.index(phone_media, css.index(desktop_rule))]
    # the desktop table has no scroll box of its own: the page scrolls
    assert desktop_rule in desktop
    start = css.index("/* phone: a version is a card")
    block = css[start : css.index("\n}\n", start)]
    # no horizontal scroll on a phone; line 1 version and family; line 2 run and date; two labelled values
    assert phone_media in block and "overflow: visible" in block
    assert (
        '"ver fam fam fam" "run date date date" "ex ex ex ex" "ref ref ref ref" "make make make make"'
        in block
    )
    assert "grid-area: menu" not in block and "grid-area: make" in block
    # the selected card is one fill with a 2 px brand rule, and no cell paints its own background over it
    assert "tr.is-open { background: var(--brand-soft); box-shadow: inset 2px 0 0 var(--brand); }" in block
    assert "tr.is-open > * { background: transparent; }" in block
    assert "td:nth-child(6):empty { display: none; }" in block  # no empty block in the card
    assert "content: attr(data-label)" in block
    versions = read_static("js", "components", "version-list.js")
    # no menu cell: the actions of a version are on its card; the labels of the two values
    assert "row-menu" not in versions and "createMenu" not in versions
    assert '"data-label": t("ui.models.versions.card_measure")' in versions


def test_the_models_area_is_drawn_from_its_own_template_script_and_stylesheet(client):
    page = client.get("/").text
    assert '<template id="view-models">' in page and 'id="models-body"' in page
    assert "/static/css/models.css" in page
    router = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert 'models: "view-models"' in router and "showModels(" in router


def test_the_models_stylesheet_uses_only_tokens_and_no_raw_colours():
    css = re.sub(
        r"/\*.*?\*/", "", (STATIC_DIR / "css" / "models.css").read_text(encoding="utf-8"), flags=re.S
    )
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgb\(|hsl\(", css), "colours belong in tokens.css"
    defined: set[str] = set()
    for sheet in ("tokens.css", "app.css", "projects.css", "models.css"):
        defined.update(
            re.findall(r"(--[\w-]+)\s*:", (STATIC_DIR / "css" / sheet).read_text(encoding="utf-8"))
        )
    used = set(re.findall(r"var\((--[\w-]+)", css))
    assert not used - defined, f"undefined custom properties: {sorted(used - defined)}"


def test_versions_are_one_line_rows_without_a_scroll_box_and_validation_is_in_the_detail():
    css = read_static("css", "models.css")
    assert ".versions-table { max-block-size: none; }" in css
    assert ".versions-line {" in css
    assert "block-size: 40px" in css[css.index(".versions-table { max-block-size: none; }") :]
    script = read_static("js", "components", "version-list.js")
    assert "col_validation" not in script and "validationCell" not in script
    assert 'class: "versions-line"' in script
    card = read_static("js", "components", "version-card.js")
    assert 'tile(t("ui.models.card.own_examples")' in card
    for language in ("en", "pt"):
        words = texts(language)
        assert "ui.models.card.own_examples" in words and "ui.models.versions.col_validation" not in words


def test_the_phone_layouts_of_train_and_review_fit_the_width():
    models = read_static("css", "models.css")
    label = read_label_css()
    assert (
        ".picker-top { flex-wrap: wrap; }" in models
        and ".picker-crumb, .picker-crumb-text { white-space: normal; overflow-wrap: anywhere;" in models
        and ".picker-summary { display: flex; flex-wrap: wrap;" in models
    )
    assert ".review-row-lower { grid-column: 1 / -1; flex-wrap: wrap;" in label
    assert ".review-row-lower { grid-column: 2;" not in label  # the levels no longer scroll inside a column


def test_a_disabled_choice_of_a_segmented_control_is_muted_and_never_struck_through():
    # the GPU option had a line through it, which reads as an error
    css = read_static("css", "models.css")
    assert '.segmented > button[aria-disabled="true"] { color: var(--muted); cursor: not-allowed; }' in css
    assert ".btn.picker-crumb, .picker-crumb, .picker-crumb-text { white-space: normal;" in css


def test_the_learn_button_of_train_spans_its_column_and_the_device_control_fits_its_choices():
    css = read_static("css", "models.css")
    assert ".side-actions { display: grid; gap: var(--space-2); justify-items: stretch;" in css
    assert (
        ".side-actions .learn-host { flex-direction: column; align-items: stretch; text-align: center; }"
        in css
    )
    assert ".train-side .field > .segmented { align-self: flex-start; }" in css


def test_a_bar_below_the_floor_of_the_measure_is_drawn_in_the_warning_colour():
    css = read_static("css", "models.css")
    assert ".mini-bar.is-below { accent-color: var(--warn); }" in css
    assert ".mini-bar.is-below::-webkit-progress-value { background: var(--warn); }" in css
    assert ".mini-bar.is-below::-moz-progress-bar { background: var(--warn); }" in css


def test_the_size_cards_share_the_row_and_a_parameter_check_uses_the_width_of_the_step():
    css = read_static("css", "models.css")
    assert ".pick-list:has(.pick-row-small) { grid-template-columns: repeat(auto-fit, " in css
    assert ".param-field-check { grid-column: 1 / -1; align-self: end; }" in css


def test_the_family_column_takes_the_room_left_and_the_short_start_counts_the_examples_once():
    css = read_static("css", "models.css")
    # a cap of 22rem made the runs table scroll sideways at 1024, 1280 and 1920 px
    assert ".run-history-table td.run-col-family { inline-size: 100%; max-inline-size: 0;" in css
    assert "@media (max-width: 1279px) { .hide-medium { display: none; } }" in css
    assert ".train-layout.is-brief .side-count { display: none; }" in css


def test_the_versions_table_lines_up_its_runs_and_shows_the_whole_family_on_a_wide_window():
    css = read_static("css", "models.css")
    assert "td:first-child > .btn:first-child { min-inline-size: 5ch; justify-content: flex-start; }" in css
    wide = css[css.index("@media (min-width: 1440px) {") :]
    assert wide.index(".versions-table tbody td { max-inline-size: 22rem; }") < wide.index("}")


def test_a_side_heading_sits_nearer_its_list_than_what_is_above():
    css = read_static("css", "models.css")
    assert ".side-label { margin: var(--space-3) 0 0;" in css and "1.33em" not in css
    assert ".side-block > .side-label { margin: var(--space-2) 0 var(--space-3); }" in css


def test_the_notes_of_this_run_share_one_size_and_one_gap():
    # 14, 13 and 12 px notes, 12 or 24 px apart, and the class chips stuck to the sentence above them
    css = read_static("css", "models.css")
    assert ".train-side > p, .train-side > .side-block > * { margin: 0; }" in css
    assert ".train-side > .side-block { display: grid; gap: var(--space-2); }" in css
    assert ".train-side .auto-row { font-size: var(--text-md); }" in css and ".side-note" not in css


def test_the_sticky_footer_of_the_run_card_cancels_the_padding_of_the_card():
    css = read_static("css", "models.css")
    assert "inset-block-end: calc(-1 * var(--space-4)); z-index: 1;" in css


def test_a_lone_version_number_is_a_tile_and_the_class_note_of_compare_is_inset():
    # the image AUROC of an anomaly version stretched across the page; the note touched the table border
    css = read_static("css", "models.css")
    assert ".run-card .metrics:has(> .metric:only-child) { grid-template-columns: minmax(0, 22rem); }" in css
    assert ".compare-caption { caption-side: bottom; padding: var(--space-2) var(--space-3);" in css
    assert ".pr-figure > .chart-table-toggle { justify-self: start; }" in css


def test_the_interval_of_a_tile_never_breaks_at_its_dash():
    # on a phone the tiles of Evaluate wrapped "0,97–" and "1,00" on two lines
    for language in ("en", "pt"):
        path = STATIC_DIR.parent.parent / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        assert "{low}\u2060–\u2060{high}" in words["ui.models.measure.interval"]


def test_the_table_of_the_images_kept_to_measure_is_as_wide_as_the_measure_below_it():
    css = read_static("css", "models.css")
    rule = css.split(".eval-reference {")[1].split("}")[0]
    assert "max-inline-size" not in rule


def test_the_note_under_the_tiles_of_a_version_keeps_a_section_gap():
    css = read_static("css", "models.css")
    assert ".run-card > div > .metrics + p { margin-block-start: var(--space-4); }" in css


def test_the_roc_curve_is_a_card_with_its_help_beside_it_on_a_wide_screen():
    css = read_static("css", "models.css")
    assert ".roc-figure { display: grid;" in css
    wide = "@media (min-width: 1200px) { .roc-figure { grid-template-columns: minmax(0, 2fr) minmax(16rem, 1fr); } }"  # noqa: E501 (CSS)
    assert wide in css


def test_each_family_of_the_learning_curve_takes_a_chart_series_colour_never_a_status_colour():
    css = read_static("css", "models.css")
    tones = re.findall(r"\.curve-tone-(\d) \{ --tone: var\(--series-(\d)\); \}", css)
    assert [(int(tone), int(series)) for tone, series in tones] == [(index, index + 1) for index in range(8)]
    assert not re.search(r"\.curve-tone-\d \{ --tone: var\(--(ok|warn|info|danger|brand)\)", css)


def test_the_measure_of_a_version_wraps_in_the_table_instead_of_ending_in_an_ellipsis():
    css = read_static("css", "models.css")
    assert ".versions-table tbody td:nth-child(5) { white-space: normal; line-height: 1.25; }" in css


def test_the_family_groups_are_as_wide_as_their_choices_and_recommended_follows_every_name():
    """The family tabs stretched over the whole row, Recommended sat far right in the size cards only."""
    css = read_static("css", "models.css")
    assert ".group-filter .way-filter { justify-self: start;" in css
    title = css[css.index(".pick-title {") :].split("}")[0]
    assert "justify-content: flex-start;" in title
