from tests.continuous_learning.web.page_helpers import css_rules, read_static


def test_the_whole_map_frame_shows_a_crosshair_for_every_tool():
    css = read_static("css", "curation.css")
    assert all("cursor: crosshair" in body for body in css_rules(css, ".cur-map-frame"))
    assert all("cursor: crosshair" in body for body in css_rules(css, ".cur-canvas") if "cursor" in body)
    scripts = "".join(
        read_static("js", "components", "curation", name)
        for name in ("map-tools.js", "map-render.js", "curation-map.js", "map-geometry.js")
    )
    assert ".cursor" not in scripts and "grab" not in scripts  # no tool turns it into a pointer or a hand


def test_the_gallery_sizes_and_the_data_header_buttons_are_44_px_tap_targets_on_a_phone():
    # at 375 px the S M L buttons were 36 px wide and Import, Export, Trash and Learn 40 px high
    curation = read_static("css", "curation.css")
    assert (
        "  .cur-gallery .btn-icon, .cur-gallery-sizes .btn { min-inline-size: var(--hit-min); }" in curation
    )
    data = read_static("css", "data.css")
    assert "  .data-actions .menu > .btn, .data-actions .btn { min-block-size: var(--hit-min); }" in data


def test_the_wide_curation_has_a_side_column_and_the_phone_never_scrolls_sideways():
    # at 1440 px the checks are one row of chips and a 22 rem column holds the clusters,
    # the regions and the selection line; at 375 px the checks wrapped in a strip that scrolled sideways
    css = read_static("css", "curation.css")
    chips = "@media (min-width: 1440px), (max-width: 767px) {\n  .cur-tiles { display: flex; flex-wrap: wrap;"
    assert chips in css
    assert "overflow-x: auto" not in css and "scroll-snap" not in css
    assert '"map clusters" "map regions" "map summary"' in css and "minmax(0, 1fr) 22rem" in css
    assert ".cur-maprow, .cur-side { display: contents; }" in css
    assert ".cur-bar-host { position: static; }" not in css
    assert ".cur-bar-host { inset-block-end: calc(3.5rem + env(safe-area-inset-bottom, 0px)); }" in css
    curation = read_static("js", "components", "curation", "curation.js")
    assert 's.side = el("div", { class: "cur-side" }, s.map.clusters, s.regionsPanel.element);' in curation
    assert len(curation.splitlines()) <= 1000


def test_a_check_chip_has_no_share_line_and_a_duplicate_card_keeps_its_actions_compact():
    # the 2 px share line read as a white line under the chip; a short card stretched its chips and buttons
    css = read_static("css", "curation.css")
    assert "  .cur-tile-bar { display: none; }" in css
    assert ".cur-group { display: flex; flex-direction: column;" in css
    assert "margin-block-start: auto; }" in css and ".cur-kept { position: absolute;" in css


def test_on_a_phone_the_zoom_buttons_sit_under_the_map_and_not_over_its_points():
    # at 375 px the floating +, −, fit and ? hid the points at the bottom of the small map
    css = read_static("css", "curation.css")
    phone = css[css.index("@media (max-width: 767px)") :]
    assert "  .cur-zoom { position: static; justify-content: flex-end; padding: var(--space-1); }" in phone
    assert "  .cur-zoom .popover { display: none; }" in phone


def test_the_map_options_panel_is_wide_enough_for_the_clustering_names_and_fits_a_phone():
    # at 18rem the select cut "k-means, number of clusters set by the app" short
    css = read_static("css", "curation.css")
    assert any(
        "inline-size: min(22rem, calc(100vw - 2rem))" in body for body in css_rules(css, ".cur-options")
    )


def test_the_map_card_hides_until_read_and_its_empty_state_is_left_aligned_like_the_others():
    css = read_static("css", "curation.css")
    assert [body.strip() for body in css_rules(css, ".cur-map[hidden]")] == ["display: none;"]
    assert not any("center" in body for body in css_rules(css, ".cur-embed-block"))


def test_the_regions_start_at_the_top_of_the_map_when_there_are_no_cluster_buttons():
    css = read_static("css", "curation.css")
    rule = (
        '.curation[data-mode="map"]:not(:has(.cur-side[hidden]))'
        ":has(.cur-side > .cur-clusters:is(:empty, [hidden])) {"
    )
    assert rule in css
    assert '"head head" "map regions" "map summary" "map ." "bar bar"' in css.split(rule)[1].split("}")[0]


def test_each_of_curation_and_map_shows_only_its_own_parts():
    css = read_static("css", "curation.css")
    assert ".curation > [hidden], .cur-head[hidden] { display: none; }" in css
    assert "tiles" not in css.split('.curation[data-mode="map"] {')[1].split("}")[0]


def test_a_group_spans_the_card_and_the_counts_of_the_checks_share_one_line_in_the_stat_style():
    css = read_static("css", "curation.css")
    assert ".cur-groups { display: grid; grid-template-columns: repeat(auto-fit, minmax(22rem, 1fr));" in css
    assert "align-items: start; padding: var(--space-3); text-align: start;" in css  # tops line up in a row
    assert ".cur-tile-count { font: var(--weight-strong) var(--text-xl) / 1.75rem var(--font);" in css


def test_the_empty_map_has_one_frame_the_card_of_the_map():
    css = read_static("css", "curation.css")
    assert any("background: none; border: none;" in body for body in css_rules(css, ".cur-embed-block"))
