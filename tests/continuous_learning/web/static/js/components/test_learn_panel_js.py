from tests.continuous_learning.web.page_helpers import (
    read_data_page,
    read_label_css,
    read_label_screen,
    read_static,
)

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
    """The header of Data took rows above the images: version box open, filters on two rows."""
    panel = read_static("js", "components", "learn-panel.js")
    assert "s.folded.open = fresh && s.openFold;" in read_static("js", "components", "learn-fold.js")
    assert "openFold: false," in read_static("js", "components", "data", "data-build.js")
    css = read_static("css", "data.css")
    # the counts share the line of the title; the reason of a disabled button is one line, whole in a tooltip
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert '<header class="page-head page-head-actions data-head">' in page
    assert '<div class="data-title">' in page
    assert "reason.title = reason.textContent = why || missing;" in panel
    # at every width the filters sit behind the Filters button, in a panel that opens under the toolbar
    assert ".library-bar[data-open] .library-controls { display: flex; }" in css
    assert "#select-all { margin-inline-start: auto; }" in css
    # "No image is kept to measure" is one line that can be closed, remembered per project and type
    bar = read_static("js", "components", "reference-bar.js")
    assert "reference_none_closed_${projectId}_${type}" in bar and "(none && closed)" in bar


def test_data_sends_a_project_of_objects_to_train_instead_of_asking_for_a_learning():
    """Boxes, polygons and masks learn in Models > Train; asking for a learning there failed."""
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
    """The failure has a Close button and goes when the next learning starts."""
    panel = read_static("js", "components", "learn-panel.js")
    failure = panel.split("function paintFailure(s) {")[1].split("\n}")[0]
    assert 'onclick: () => dismissFailure(s) }, icon("close")' in failure
    dismiss = panel.split("function dismissFailure(s) {")[1]
    assert 'Object.assign(s, { failure: null, failureCode: "" });' in dismiss


def test_the_learn_button_of_the_anomaly_type_counts_its_normal_images():
    panel = read_static("js", "components", "learn-panel.js")
    assert "item.reserved === true" in panel
    assert "learnLabel(s, newest, state)" in panel
    words = read_static("js", "components", "learn-texts.js")
    assert 's.type === "anomaly" && state' in words
    assert "state.per_class[s.normalId]" in words
    assert 't("ui.learn.button_normal", { count, shown: formatNumber(count) })' in words
    assert 't("ui.learn.button_again_normal"' in words
