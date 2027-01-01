# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import (
    JOB_LISTS_LAPSE,
    STATIC_DIR,
    needs_node,
    node_json,
    read_box_screen,
    read_static,
)

from continuous_learning.core.errors import texts

MODULE = ("components", "project-summary.js")
URLS = {
    name: json.dumps(STATIC_DIR.joinpath("js", *path).as_uri())
    for name, path in {
        "project": ("shell", "current-project.js"),
        "filter": ("shell", "image-filter.js"),
        "i18n": ("shell", "i18n.js"),
        "icons": ("shell", "icons.js"),
    }.items()
}
WORDS = json.dumps(
    {key: text for key, text in texts("en").items() if key.startswith(("ui.next.", "ui.learn.button"))}
)

SUMMARY = (
    JOB_LISTS_LAPSE
    + """
window.addEventListener = () => {};
window.removeEventListener = () => {};
globalThis.location = { hash: "" };
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
let answers = {};
globalThis.fetch = async (url) => {
  const path = String(url).split("?")[0];
  const found = Object.entries(answers).find(([end]) => path.endsWith(end));
  return { ok: true, status: 200, json: async () => (found ? found[1] : {}), headers: new Headers() };
};
(await import("""
    + URLS["project"]
    + """)).setCurrentProject({ id: "p1", name: "Cats" });
const filters = await import("""
    + URLS["filter"]
    + """);
const words = async () => {
  const real = globalThis.fetch;
  globalThis.fetch = async () => ({ ok: true, json: async () => ("""
    + WORDS
    + """) });
  await (await import("""
    + URLS["i18n"]
    + """)).setLanguage("en", false);
  globalThis.fetch = real;
};
const mount = async ({ type = "classification", classes = 2, images = 10, labeled = 0, references = 0, suggestions = null, models = [], current = null, suggesting = null, perClass = {}, multi = false, jobs = [], goal = null, complete = 0 } = {}) => {
  document.dispatchEvent(new CustomEvent("cl:queue"));  // the API forgets the summary it kept
  answers = {
    "/tasks": { tasks: [{ id: 7, name: "Task 7", images, labeled, references }] },
    "/labels/summary": { per_class: perClass, teaching_per_class: perClass, reference: { total: references }, suggestions, complete },
    "/models": { models, current, suggesting },
    "/api/types": { types: [] },
    "/api/jobs": { jobs },
    "/goal": goal === null ? {} : { per_class: goal },
  };
  const places = Object.fromEntries(["nextStep", "metrics", "labels", "types", "tasks", "classes"].map((name) => [name, document.createElement("section")]));
  const project = { id: "p1", name: "Cats", type, multi_label: multi, typeList: [{ id: type, labeled, classes: [] }], classes: Array.from({ length: classes }, (_, n) => ({ id: `c${n}`, name: `c${n}`, color: "#ff0000" })) };
  const asked = [];
  globalThis.fetch = ((real) => async (url, init) => (init?.method === "POST" ? (asked.push([String(url), init.body]), { ok: true, status: 200, json: async () => ({}), headers: new Headers() }) : real(url, init)))(globalThis.fetch);
  await mod.mountProjectSummary(places, project, { onAddClasses() {}, onTypeAdded() {} });
  const band = places.nextStep;
  const actions = band.querySelector(".next-step-actions");
  return { title: band.querySelector("h2").textContent, text: band.querySelector("p").textContent, actions: actions.children.length,
    href: actions.querySelector("a")?.getAttribute("href") ?? null, button: actions.textContent, icon: actions.querySelector("path")?.getAttribute("d") ?? null, result: band.querySelector(".next-step-result"),
    metrics: places.metrics.textContent, tasks: places.tasks, asked, buttons: [...actions.querySelectorAll("button")], all: Object.values(places).map((node) => node.textContent).join(" ") };
};
"""
)


@needs_node
def test_the_project_page_picks_the_next_step_from_classes_images_and_labels():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const steps = [await mount({ classes: 0 }), await mount({ images: 0 }), await mount({ images: 10, labeled: 0 })];
        steps[2].tasks.querySelectorAll("button").find((node) => node.textContent === "ui.tasks.show").click();
        return { steps: steps.map((step) => [step.button, step.href, step.actions]), metrics: steps[2].metrics,
          soon: steps.some((step) => step.all.includes("ui.type.soon")), task: [filters.takeRequestedTask("p1"), location.hash] };
        """,
    )
    assert shown["steps"] == [
        ["ui.next.add_classes", None, 1],
        ["ui.next.images.action", "#/p/p1/data?import=folder", 1],
        ["ui.next.label.action", "#/p/p1/label", 1],
    ]
    assert "ui.next.stat.images" in shown["metrics"] and "ui.next.stat.labeled" in shown["metrics"]
    assert shown["soon"] is False  # types that arrive later are not advertised on the page
    assert shown["task"] == [7, "#/p/p1/data"]


@needs_node
def test_a_project_with_no_images_shows_no_labels_card_and_no_labeled_bar_and_the_text_ends_at_the_classes_when_it_has_images():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const empty = await mount({ classes: 0, images: 0 });
        const full = await mount({ classes: 0, images: 10 });
        return { empty: [empty.text, empty.metrics.includes("ui.next.stat.labeled")], full: [full.text, full.metrics.includes("ui.next.stat.labeled")] };
        """,
    )
    assert shown["empty"] == ["ui.next.classes.text", False]
    assert shown["full"] == ["ui.next.classes.text_images", True]


@needs_node
def test_a_project_with_no_classes_says_so_once_and_has_no_classes_tile_or_count():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const none = await mount({ classes: 0 });
        const some = await mount({ classes: 2 });
        return { none: [none.metrics.includes("ui.next.stat.classes"), none.all], some: [some.metrics.includes("ui.next.stat.classes"), some.all] };
        """,
    )
    assert shown["none"][0] is False and shown["some"][0] is True
    assert shown["none"][1].count("ui.project.classes.empty_overview") == 1
    # the next step adds the first classes: no second control for the same thing
    assert "ui.project.manage_classes" not in shown["none"][1]
    assert "ui.project.manage_classes" in shown["some"][1]
    assert "ui.project.classes.empty_overview" not in shown["some"][1]


@needs_node
def test_a_multi_label_project_says_an_image_can_get_several_classes():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const steps = [await mount({ classes: 0, images: 0, multi: true }), await mount({ classes: 0, multi: true }), await mount({ multi: true })];
        return steps.map((step) => step.text);
        """,
    )
    assert shown == ["ui.next.classes.text_multi", "ui.next.classes.text_multi_images", "ui.next.label.text"]


@needs_node
def test_the_next_step_follows_the_classes_the_images_and_the_labels():
    expression = (
        "[[0, 0, 0], [2, 0, 0], [2, 5, 0], [2, 5, 2], [2, 5, 5]]"
        ".map(([classes, images, labeled]) => pickNextStep({classes, images, labeled}))"
    )
    steps = node_json(MODULE, "pickNextStep", expression)
    assert steps == ["classes", "images", "label", "keep", "done"]


@needs_node
def test_with_every_class_at_its_goal_the_next_step_offers_to_learn_and_to_keep_labeling():
    expression = (
        "[[0, true], [0, false], [1, true]].map(([versions, goalReached]) =>"
        " pickNextStep({classes: 2, images: 40, labeled: 20, versions, goalReached}))"
    )
    # before the first version only: once one exists, Label and Overview offer to suggest or learn again
    assert node_json(MODULE, "pickNextStep", expression) == ["goal", "keep", "keep"]
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const reached = await mount({ images: 40, labeled: 20, perClass: { c0: 10, c1: 10 }, goal: 10 });
        const short = await mount({ images: 40, labeled: 19, perClass: { c0: 10, c1: 9 }, goal: 10 });
        return [reached, short].map((step) => [step.title, step.actions, step.href]);
        """,
    )
    assert shown[0] == ["ui.next.goal.title", 2, "#/p/p1/models/train"]
    assert shown[1] == ["ui.next.keep.title", 1, "#/p/p1/label"]
    for lang in ("en", "pt"):
        assert "{summary}" in texts(lang)["ui.next.goal.text"]


@needs_node
def test_the_next_step_says_a_learning_runs_instead_of_offering_to_learn():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const running = { id: "j1", kind: "learn_and_suggest", state: "running", params: { type: "classification" } };
        const idle = await mount({ images: 10, labeled: 10, references: 2 });
        const busy = await mount({ images: 10, labeled: 10, references: 2, jobs: [running] });
        const other = await mount({ images: 10, labeled: 10, references: 2, jobs: [{ ...running, params: { type: "detection" } }] });
        return [idle, busy, other].map((step) => [step.title, step.href]);
        """,
    )
    assert (
        shown[0][0] == "ui.next.ready.title" and shown[2] == shown[0]
    )  # another type's learning is not this one's
    assert shown[1][0] == "learn_and_suggest" and shown[1][1].endswith("/runs")  # named as Activity names it


@needs_node
def test_the_next_step_offers_to_resume_a_paused_learning_instead_of_starting_a_second_one():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const paused = { id: "j1", kind: "learn_and_suggest", state: "cancelled", resumable: true, params: { type: "classification" } };
        const call = { images: 10, labeled: 10, references: 2 };
        const step = await mount({ ...call, jobs: [paused] });
        step.buttons[0].click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        const lost = await mount({ ...call, jobs: [{ ...paused, resumable: false }] });
        const later = await mount({ ...call, jobs: [{ ...paused, id: "j2", state: "done", resumable: false }, paused] });
        return { step: [step.title, step.text, step.button, step.href], asked: step.asked.map(([url]) => url), lost: lost.title, later: later.title };
        """,
    )
    assert shown["step"] == ["ui.next.paused.title", "ui.next.paused.text", "ui.learn.resume", None]
    assert shown["asked"] == ["/api/jobs/j1/resume"]
    assert shown["lost"] == shown["later"] == "ui.next.ready.title"  # nothing left to resume: learn as before


@needs_node
def test_the_next_step_offers_to_suggest_on_the_images_the_answering_version_has_not_seen():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const head = { number: 1, type: "classification", artefact: { kind: "head" }, measure: { status: "measured" } };
        const suggestions = { to_review: 0, to_label: 7 };
        const call = { images: 10, labeled: 3, suggestions, models: [head], current: 1 };
        const offered = await mount(call);
        offered.buttons[0].click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        const running = await mount({ ...call, jobs: [{ id: "j2", kind: "ml_predict", state: "running", params: { type: "classification" } }] });
        const memory = await mount({ ...call, models: [{ ...head, artefact: { kind: "memory" } }] });
        const nothing = await mount({ ...call, current: null });
        const live = await mount({ ...call, current: null, suggesting: 1 });
        return { steps: [offered, running, memory, nothing, live].map((step) => [step.actions, step.button]), asked: offered.asked.map(([url, body]) => [url, JSON.parse(body).model]) };
        """,
    )
    steps = shown["steps"]
    assert steps[0][0] == 2 and "ui.next.suggest.action" in steps[0][1]
    assert steps[1][0] == 2 and "ui.models.predict.working" in steps[1][1]
    assert steps[2][0] == 1 and steps[3][0] == 1  # a version that cannot answer, or none suggests: no button
    assert steps[4][0] == 2 and "ui.next.suggest.action" in steps[4][1]  # none current: the newest
    assert [(url.endswith("/predict"), model) for url, model in shown["asked"]] == [(True, 1)]


@needs_node
def test_the_next_step_points_at_the_review_when_only_suggestions_are_left():
    cases = "[[100, 5, 0, 95], [100, 5, 30, 65], [100, 5, 30, 0], [100, 100, 0, 0], [100, 0, 0, 100]]"
    expression = (
        f"{cases}.map(([images, labeled, toLabel, toReview]) =>"
        " pickNextStep({classes: 2, images, labeled, toLabel, toReview}))"
    )
    steps = node_json(MODULE, "pickNextStep", expression)
    # suggestions wait and every image has one: review; images still to label, or none waiting: as before
    assert steps == ["review", "keep", "keep", "done", "review"]
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const step = await mount({ images: 100, labeled: 5, suggestions: { to_review: 95, to_label: 0 } });
        return [step.button, step.href];
        """,
    )
    assert shown == ["ui.next.review.action", "#/p/p1/label?segment=review"]


@needs_node
def test_the_next_step_points_to_the_versions_once_the_project_has_some():
    cases = "[[0, false], [9, false], [9, true], [0, true], [1, false], [1, true]]"
    expression = (
        f"{cases}.map(([versions, hasCurrent]) => [0, 3].map((references) =>"
        " pickNextStep({classes: 2, images: 100, labeled: 100 - references, references,"
        " versions, hasCurrent})))"
    )
    steps = node_json(MODULE, "pickNextStep", expression)
    # every image that can be labeled is labeled (the references are not labeled)
    # no versions: as before; versions and none current: choose one; one current: up to date; a single
    # version that is not current: make it current, so there is something to choose among
    expected = [["done", "ready"], ["versions", "versions"], ["current", "current"], ["done", "ready"]]
    assert steps == [*expected, ["version", "version"], ["current", "current"]]
    left = "pickNextStep({classes: 2, images: 100, labeled: 50, versions: 9, hasCurrent: false})"
    assert node_json(MODULE, "pickNextStep", left) == "keep"
    unmeasured = "{classes: 2, images: 100, labeled: 100, versions: 1, hasCurrent: true, measured: false}"
    unmeasured = f"pickNextStep({unmeasured})"
    assert node_json(MODULE, "pickNextStep", unmeasured) == "unmeasured"


@needs_node
def test_the_overview_reads_the_versions_and_opens_models_with_the_models_icon():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        await words();
        const icons = await import("""
        + URLS["icons"]
        + """);
        const drawn = (name) => icons.icon(name).querySelector("path").getAttribute("d");
        const several = await mount({ images: 10, labeled: 10, models: [{ number: 1 }, { number: 2 }] });
        const one = await mount({ images: 10, labeled: 10, models: [{ number: 4 }] });
        const current = await mount({ images: 10, labeled: 10, models: [{ number: 1, measure: { status: "measured" } }, { number: 2 }], current: 1 });
        return { several: [several.title, several.href], one: [one.button, one.href], current: current.title,
          icon: [one.icon === drawn("models"), drawn("models") !== drawn("folder")],
          learn: (await mount({ images: 10, labeled: 10 })).icon === drawn("sparkle") };
        """,
    )
    english = texts("en")
    assert shown["several"] == [
        english["ui.next.versions.title"],
        "#/p/p1/models/versions",
    ]
    assert "m4" in shown["one"][0] and shown["one"][1] == "#/p/p1/models/versions"
    assert shown["current"] == english["ui.next.current.title"]
    assert shown["icon"] == [True, True]
    assert shown["learn"]  # a step that learns uses the sparkle of the Learn button of Data
    for language in ("en", "pt"):
        words = texts(language)
        assert "{model}" in words["ui.next.version.text"] and words["ui.next.version.title"]


@needs_node
def test_hidden_reference_labels_are_not_work_to_do_in_the_next_step():
    cases = (
        "[[2, 100, 10, 90], [2, 100, 4, 90], [2, 100, 0, 90], "
        "[2, 100, 0, 100], [2, 100, 5, 0], [2, 100, 100, 0]]"
    )
    expression = (
        f"{cases}.map(([classes, images, labeled, references]) => "
        "pickNextStep({classes, images, labeled, references}))"
    )
    steps = node_json(MODULE, "pickNextStep", expression)
    assert steps == ["ready", "keep", "label", "measure", "keep", "done"]
    sums = "[labelableImages(1344, 1284), labelableImages(5), labelableImages(3, 9)]"
    assert node_json(MODULE, "labelableImages", sums) == [60, 5, 0]


@needs_node
def test_the_next_step_says_the_labeled_images_in_the_sentence_of_the_other_screens():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        await words();
        const keep = await mount({ images: 100, labeled: 4, references: 90 });
        return keep.text;
        """,
    )
    assert (
        shown == "ui.label.progress.text · ui.data.count.references. 6 to go."
    )  # the same sentence as Data, the list, the tile and the task


@needs_node
def test_the_images_kept_to_measure_are_said_once_on_the_overview_when_the_next_step_is_not_to_keep_them():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        await words();
        const ready = await mount({ images: 100, labeled: 10, references: 90 });
        const only = await mount({ images: 90, labeled: 0, references: 90 });
        const count = (text) => text.split("ui.data.count.references").length - 1;
        return [count(ready.text), count(ready.tasks.textContent), count(ready.metrics), count(only.tasks.textContent)];
        """,
    )
    assert shown == [
        0,
        0,
        1,
        1,
    ]  # the banner and the task row leave it to the labeled tile; a task of only those says it


@needs_node
def test_a_segmentation_project_has_its_own_words_in_overview_settings_and_the_info_tab():
    """No classification or detection wording on the segmentation screens."""
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const steps = [await mount({ type: "segmentation", classes: 0 }), await mount({ type: "segmentation", images: 10, labeled: 0 })];
        return steps.map((step) => [step.text, step.metrics.includes("ui.next.stat.tasks")]);
        """,
    )
    assert shown == [["ui.next.classes.text_shapes_images", False], ["ui.next.label.text_shapes", False]]
    panel = read_static("js", "components", "class-panel.js")
    assert '"ui.project.classes.intro_shapes"' in panel and 't("ui.project.classes.counted"' in panel
    assert 'term: s.shaped ? "ui.shapes.info.boxes" : "ui.boxes.info.boxes"' in read_box_screen()
    for lang in ("en", "pt"):
        words = texts(lang)
        for step in ("classes", "label", "ready", "done"):
            assert words[f"ui.next.{step}.text_shapes"] != words[f"ui.next.{step}.text"]
        assert "normal" not in words["ui.project.classes.intro_shapes"].lower()
        assert (
            "{reference}" in words["ui.project.classes.counted"]
            and "{total}" in words["ui.project.classes.counted"]
        )


@needs_node
def test_every_image_labeled_with_no_version_points_to_models():
    """With all examples labeled and nothing to measure, Models is the primary next step."""
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const boxes = await mount({ type: "detection", images: 10, labeled: 10 });
        await words();
        const classes = await mount({ images: 10, labeled: 10, perClass: { c0: 6, c1: 4 } });
        const several = await mount({ images: 10, labeled: 10, perClass: { c0: 8, c1: 7 }, multi: true });
        return [boxes.button, boxes.href, classes.button, several.button];
        """,
    )
    # a type that learns from its button says its examples as Data and Label do
    # an image of several classes is one example
    assert shown == [
        "ui.next.done.action",
        "#/p/p1/models/train",
        "Learn from 10 examples",
        "Learn from 10 examples",
    ]
    for lang in ("en", "pt"):
        words = texts(lang)
        assert words["ui.next.done.title"] == words["ui.next.ready.title"]
        assert words["ui.next.done.action"] == words["ui.learn.to_train"]
        for suffix in ("", "_boxes", "_shapes"):
            assert "xport" not in words[f"ui.next.done.text{suffix}"]


@needs_node
def test_each_step_has_one_button_named_like_its_action():
    """No step offers the same three area links: one primary button says what happens."""
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const cases = [{ classes: 0 }, { images: 0 }, { labeled: 0 }, { labeled: 4 }, { labeled: 10 }, { labeled: 10, models: [{ number: 1 }] }];
        const steps = [];
        for (const counts of cases) {
          steps.push((await mount(counts)).actions);
        }
        return steps;
        """,
    )
    assert shown == [1] * 6
    steps = ("images", "measure", "label", "keep", "review", "ready", "done", "version", "versions")
    for lang in ("en", "pt"):
        words = texts(lang)
        assert "{review}" in words["ui.next.review.action"] and "{model}" in words["ui.next.version.action"]
        for step in (*steps, "current", "unmeasured"):
            assert words[f"ui.next.{step}.action"]


@needs_node
def test_after_a_learning_the_overview_says_how_good_the_newest_version_is():
    """The make-current step shows the main metric with its interval, or that it cannot be measured yet."""
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        await words();
        const range = { value: 0.81, low: 0.7, high: 0.9 };
        const measured = await mount({ images: 10, labeled: 10, models: [{ number: 2 }, { number: 3, measure: { status: "measured", n: 40, macro_f1: range } }] });
        const short = await mount({ images: 10, labeled: 10, models: [{ number: 1, measure: { status: "not_enough_data", n: 2 } }] });
        const learning = await mount({ labeled: 4 });
        const sets = await mount({ images: 10, labeled: 10, models: [{ number: 2 }, { number: 4, measure: { status: "measured", multi_label: true, n: 40, micro_f1: 0.77, macro_f1: 0.7 } }] });
        const line = (step) => [step.result.textContent, step.result.querySelector("a").getAttribute("href")];
        return { measured: line(measured), short: line(short), learning: learning.result, sets: line(sets)[0] };
        """,
    )
    english = texts("en")
    assert "m3" in shown["measured"][0] and "0.81" in shown["measured"][0] and "40" in shown["measured"][0]
    assert shown["measured"][1] == "#/p/p1/evaluate" and shown["measured"][0].endswith(
        english["ui.next.result.evaluate"]
    )
    assert "m1" in shown["short"][0]
    assert shown["learning"] is None
    assert "0.77" in shown["sets"] and "NaN" not in shown["sets"] and "–" not in shown["sets"]
    for lang in ("en", "pt"):
        words = texts(lang)
        measured = words["ui.next.result.measured"]
        assert all(f"{{{name}}}" in measured for name in ("model", "metric", "value", "low", "high", "n"))
        assert "{model}" in words["ui.next.result.not_enough"] and words["ui.next.result.evaluate"]


@needs_node
def test_the_first_version_step_says_why_it_had_nothing_to_suggest_on():
    """Every image a person can label is labeled: the step names the images kept to measure, never its suggestions."""
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        await words();
        const kept = await mount({ images: 200, labeled: 70, references: 130, models: [{ number: 1 }] });
        const none = await mount({ images: 10, labeled: 10, models: [{ number: 1 }] });
        return [kept.text, none.text];
        """,
    )
    assert "130" in shown[0] and "m1" in shown[0] and "130" not in shown[1]
    for lang in ("en", "pt"):
        words = texts(lang)
        assert "{references}" in words["ui.next.version.text_references"]
        assert "{references}" not in words["ui.next.version.text"]


@needs_node
def test_each_task_row_has_open_and_label_side_by_side_with_no_menu():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const { tasks } = await mount();
        const actions = tasks.querySelector(".task-actions");
        return [[...actions.querySelectorAll("button")].map((b) => [b.textContent, b.getAttribute("aria-label")]), actions.querySelector(".menu") === null];
        """,
    )
    assert shown == [
        [
            ["ui.tasks.show", "ui.tasks.show_named"],
            ["ui.project.tasks.label", "ui.project.tasks.label_named"],
        ],
        True,
    ]


@needs_node
def test_a_damaged_tasks_file_replaces_the_counts_by_a_notice_that_names_it():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        globalThis.fetch = async () => ({ ok: false, status: 409, headers: new Headers(),
          json: async () => ({ code: "damaged_file", params: { file: "tasks.json" } }) });
        const places = Object.fromEntries(["nextStep", "metrics", "labels", "types", "tasks", "classes"].map((name) => [name, document.createElement("section")]));
        const project = { id: "p1", name: "Cats", type: "detection", typeList: [], classes: [] };
        await mod.mountProjectSummary(places, project, { onAddClasses() {}, onTypeAdded() {}, onTrashed() {} });
        return { title: places.tasks.querySelector("h2")?.textContent ?? null, tasks: places.tasks.hidden,
          hidden: ["nextStep", "metrics", "labels", "types", "classes"].map((name) => places[name].hidden),
          toasts: toasts.children.length };
        """,
    )
    assert shown == {"title": "ui.damaged.title", "tasks": False, "hidden": [True] * 5, "toasts": 0}


@needs_node
def test_the_complete_images_have_a_tile_only_when_they_are_not_the_labeled_ones_again():
    shown = dom_run(
        MODULE,
        SUMMARY
        + """
        const tile = async (complete) => (await mount({ type: "detection", labeled: 5, complete })).metrics.includes("ui.next.stat.complete");
        return [await tile(5), await tile(3), (await mount({ labeled: 5 })).metrics.includes("ui.next.stat.complete")];
        """,
    )
    # the same number under two names reads as two things; a type without boxes has no such tile
    assert shown == [False, True, False]
