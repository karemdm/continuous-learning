from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts


@needs_node
def test_the_chart_puts_the_first_epoch_on_the_left_the_last_on_the_right_and_high_values_up():
    box = "{width: 400, height: 150, left: 40, right: 10, top: 10, bottom: 20}"
    expression = (
        f"(() => {{ const layout = chartLayout([{{epoch: 1, value: 0}}, {{epoch: 5, value: 1}}], 5, [0, 1], {box});"  # noqa: E501 (JavaScript)
        " return [layout.points, layout.xTicks.map((tick) => tick.epoch), layout.yTicks.length,"
        " niceMax([0.34, 1.7]), niceMax([])]; })()"
    )
    points, ticks, y_ticks, top, floor = node_json(
        ("components", "run-chart.js"), "chartLayout, niceMax", expression
    )
    assert points[0]["x"] == 40 and points[1]["x"] == 390  # the plot spans the width minus the margins
    assert points[0]["y"] > points[1]["y"]  # y grows downwards: the higher value is higher on screen
    assert ticks[0] == 1 and ticks[-1] == 5 and y_ticks == 3
    assert top == 2 and floor == 0.1


@needs_node
def test_the_map50_of_a_segmentation_run_is_named_mask_ap50():
    rows = "[{epoch: 1, val_map50: 0.2}]"
    expression = (
        f"[metricOf({rows}, 'segmentation').title, metricOf({rows}, 'detection').title, metricOf({rows}).key]"
    )
    titles = node_json(("components", "run-chart.js"), "metricOf", expression)
    assert titles == ["ui.models.chart.mask_ap", "ui.models.chart.box_map", "val_map50"]


@needs_node
def test_a_run_with_no_epoch_yet_is_named_by_the_measure_of_its_type():
    expression = (
        "[metricOf([], 'detection').key, metricOf([], 'segmentation', {produces: ['region_probs']}).key,"
        " metricOf([], 'segmentation', {produces: ['instance_masks']}).title,"
        " metricOf([], 'classification').key]"
    )
    keys = node_json(("components", "run-chart.js"), "metricOf", expression)
    assert keys == ["val_map50", "val_miou", "ui.models.chart.mask_ap", "val_macro_f1"]


@needs_node
def test_the_chart_follows_the_measure_of_the_run_and_the_best_epoch_is_of_that_measure():
    names = "metricOf"
    expression = (
        "[metricOf([{epoch: 1, val_miou: 0.2}, {epoch: 2, val_miou: 0.4}]).key,"
        " metricOf([{epoch: 1, val_ap50: 0.2}]).key, metricOf([{epoch: 1, val_map50: 0.2}]).key,"
        " metricOf([{epoch: 1, val_macro_f1: 0.2, val_accuracy: 0.5}]).key, metricOf([]).key,"
        " metricOf(undefined).key,"
        " metricOf([{epoch: 1, val_miou: 0.2}]).title, metricOf([{epoch: 1, val_ap50: 0.2}]).best]"
    )
    keys = node_json(("components", "run-chart.js"), names, expression)
    assert keys[:6] == ["val_miou", "val_ap50", "val_map50", "val_macro_f1", "val_macro_f1", "val_macro_f1"]
    assert keys[6:] == ["ui.models.chart.miou", "ui.models.run.best_mask_ap"]
    history = "[{epoch: 1, val_miou: 0.3}, {epoch: 2, val_miou: 0.5}, {epoch: 3, val_miou: 0.4}]"
    best = node_json(
        ("shell", "families.js"),
        "bestEpoch",
        f"[bestEpoch({history}, 'val_miou'), bestEpoch({history}), bestEpoch([], 'val_miou')]",
    )
    assert best == [2, 1, None]  # without the key no row beats the first: the default is the macro-F1
    chart = read_static("js", "components", "run-chart.js")
    assert "row[metric.key]" in chart and "text: t(metric.title)" in chart
    assert "bestEpoch(history, metric.key)" in read_static("js", "components", "run-detail.js")
    assert "metricOf(run.history, run.type).key" in read_static("js", "components", "run-list.js")
    for language in ("en", "pt"):
        words = texts(language)
        for key in ("miou", "mask_ap", "box_map"):
            assert words[f"ui.models.chart.{key}"] and words[f"ui.models.run.best_{key}"]
