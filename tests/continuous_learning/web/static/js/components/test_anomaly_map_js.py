from tests.continuous_learning.web.page_helpers import (
    read_component,
    read_label_css,
    read_label_screen,
    read_static,
)


def test_show_where_is_off_by_default_remembered_and_says_why_it_is_disabled():
    code = read_static("js", "components", "anomaly-map.js")
    assert 'readSetting(KEY + projectId, "off") === "on"' in code
    assert 'writeSetting(KEY + projectId, on ? "on" : "off")' in code
    for reason in ("kept_to_measure", "no_version", "no_map"):
        assert f"ui.anomaly.where.{reason}" in code
    screen = read_label_screen()
    assert 'pageKey("label.where")' in screen and 'canvas.layer("heatmap")' in screen
    assert "rail.setDisabled" in screen


def test_show_where_does_not_toggle_without_a_map_and_the_defect_region_says_why_it_is_disabled():
    code = read_static("js", "components", "anomaly-map.js")
    assert "if (reason !== null)" in code and "onBlocked(t(REASONS[reason]" in code
    region = read_static("js", "components", "anomaly-region.js")
    assert 'readSetting(KEY + projectId, "on") !== "off"' in region
    assert 'writeSetting(KEY + projectId, on ? "on" : "off")' in region
    assert "/defect-region.png" in region and 'onBlocked(t("ui.anomaly.region.none"))' in region
    screen = read_label_screen()
    assert 'rail.setPressed("where", on && reason === null)' in screen
    assert 'canvas.layer("labels")' in screen and "region?.setImage(image)" in screen
    assert 'pageKey("label.region")' in screen
    css = read_label_css()
    assert ".canvas-layer .anomaly-region" in css


def test_the_anomaly_map_is_not_asked_for_before_the_first_version():
    # every image logged a 404 no_anomaly_map in the console of a project with no version
    where = read_component("anomaly-map.js")
    assert "if (imageId === null || !hasVersion()) {" in where
    assert where.index("!hasVersion()") < where.index("await api(`${base}/maps/${imageId}`")
    assert "hasVersion: () => s.loadedModel !== null," in read_static(
        "js", "components", "label", "label-init.js"
    )
