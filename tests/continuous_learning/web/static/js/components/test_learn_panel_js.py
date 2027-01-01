# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run, page_script
from tests.continuous_learning.web.page_helpers import (
    JOB_LISTS_LAPSE,
    LABEL_FIXTURE,
    STATIC_DIR,
    needs_node,
    read_data_page,
    read_label_css,
    read_static,
)

from continuous_learning.core.errors import texts

MODULE = ("components", "learn-panel.js")
EN_TEXTS = json.dumps(str(STATIC_DIR.parents[1] / "i18n" / "en.json"))
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

# the server of the panel: `routes` maps a part of the path to [status, body] or to a function of the request
PANEL = (
    JOB_LISTS_LAPSE
    + """
globalThis.location = { hash: "" };
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const requests = [];
const card = (number, extra = {}) => ({ number, family: "f1", variant: "v1", head: "linear", support: { n: 10 }, measure: { status: "none", n: 0 }, ...extra });
const state = (extra = {}) => ({ can_learn: true, classes_ready: 2, new_since_last: 0, per_class: {}, min_classes: 2, ...extra });
const routes = {
  "/api/families": [200, { families: [{ id: "f1", functionality: "classification" }, { id: "f2", functionality: "anomaly" }] }],
  "/models": [200, { models: [], current: null, state: state() }],
  "/api/jobs?project": [200, { jobs: [] }],
};
const answer = (path, request) => {
  const found = Object.keys(routes).filter((part) => path.includes(part)).sort((a, b) => b.length - a.length)[0];
  const value = found === undefined ? [404, {}] : routes[found];
  return typeof value === "function" ? value(request) : value;
};
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  if (path.startsWith("/api/i18n/")) {
    const { readFileSync } = await import("node:fs");
    const texts = JSON.parse(readFileSync("""
    + EN_TEXTS
    + """, "utf-8"));
    return { ok: true, status: 200, json: async () => texts, headers: new Headers() };
  }
  const request = { path, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : null };
  requests.push(request);
  const [status, body] = answer(path, request);
  return { ok: status < 300, status, json: async () => body, headers: new Headers() };
};
const settle = async () => { for (let i = 0; i < 20; i += 1) await tick(); };
const panelOf = async (options = {}) => {
  const learned = [];
  const panel = mod.createLearnPanel({ projectId: "p1", type: "classification", signal: new AbortController().signal, onLearned: (result) => learned.push(result), ...options });
  document.body.append(panel.button, panel.card);
  await settle();
  return { panel, learned, button: panel.button.querySelector(".learn-button"), reason: panel.button.querySelector(".learn-reason") };
};
const label = (button) => button.querySelector(".learn-label").textContent;
const paths = () => requests.map((r) => `${r.method} ${r.path}`);
const english = async () => (await import("""
    + I18N_URL
    + """)).setLanguage("en", false);
"""
)


@needs_node
def test_label_folds_the_model_banner_into_one_line_with_details():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/models"] = [200, { models: [card(1)], current: null, state: state({ new_since_last: 3 }) }];
        const { panel } = await panelOf({ fold: true });
        const folded = panel.card.querySelector("details.learn-fold");
        return [Boolean(folded), folded.open, folded.querySelector(".learn-summary-more").textContent, panel.card.classList.contains("is-folded")];
        """,
    )
    assert shown == [True, True, "ui.learn.fold.details", True]


@needs_node
def test_the_fold_line_says_how_many_examples_the_version_learned_from():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        await english();
        const lines = [];
        for (const [n, toTrain] of [[70, false], [1, true], [0, false]]) {
          routes["/models"] = [200, { models: [card(1, { support: { n } })], current: null, state: state({}) }];
          const { panel } = await panelOf({ fold: true, toTrain });
          lines.push(panel.card.querySelector(".learn-summary-text").textContent);
        }
        return lines;
        """,
    )
    assert shown == [
        "Current version m1, learned from 70 examples.",
        "Current version m1, trained on 1 image.",
        "Current version m1.",
    ]


def label_screen(script):
    """Run a script with the Label screen of a classification project ready to open (``openLabel``)."""
    return dom_run(("components", "label", "label-screen.js"), page_script() + LABEL_FIXTURE + script)


FAMILIES = '{ "/api/families": { families: [{ id: "f", functionality: "classification", approach: "memory", variants: [{ id: "s" }] }] } }'


@needs_node
def test_label_asks_for_the_folded_panel_with_the_short_names_of_the_segments():
    shown = label_screen(
        """
        const root = await openLabel(labelRoutes());
        const card = root.querySelector(".learn-card, .is-folded");
        return [Boolean(root.querySelector("details.learn-fold")), Boolean(card?.classList.contains("is-folded")),
          root.textContent.includes("ui.review.segment_short.review")];
        """
    )
    assert shown == [True, True, True]


def test_the_answer_strip_sits_under_the_image_on_a_phone():
    """A stylesheet contract: no script run shows the layout of a phone."""
    css = read_label_css()
    phone = css[
        css.index("/* phones: a level chip shows its icon") : css.index(
            "/* the filter chips of the levels */"
        )
    ]
    assert "position: sticky; inset-block-end: calc(3.5rem" in phone  # the answers stay above the bottom bar
    assert ".label-stage-top > .label-current:has(.answer-buttons) { grid-row: 5;" in phone


@needs_node
def test_the_panel_reads_only_the_families_of_its_kind():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        await panelOf({ type: "anomaly" });
        return paths().filter((path) => path.includes("/api/families"));
        """,
    )
    assert shown == ["GET /api/families?functionality=anomaly"]


@needs_node
def test_a_panel_given_the_catalogue_does_not_read_the_families_again():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const families = [{ id: "f1", functionality: "classification" }];
        await panelOf({ families });
        const none = await panelOf({ families: [{ id: "f2", functionality: "anomaly" }] });
        return [paths().filter((path) => path.includes("/api/families")), paths().filter((path) => path.endsWith("/models"))];
        """,
    )
    assert shown[0] == []
    assert len(shown[1]) == 1  # a kind with no family in the catalogue does not read the models either


@needs_node
def test_a_learning_that_was_queued_before_the_panel_was_drawn_is_followed_again():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        // the embedding that queues the learning counts too
        routes["/api/jobs?project"] = [200, { jobs: [{ id: "e1", kind: "ml_embed", state: "running", params: { learn_type: "classification" } }] }];
        routes["/api/jobs/e1"] = [200, { id: "e1", kind: "ml_embed", state: "done", result: { next_job: "l1" } }];
        routes["/api/jobs/l1"] = [200, { id: "l1", kind: "learn_and_suggest", state: "done", result: { model: 1 } }];
        const { learned, panel } = await panelOf();
        return { followed: paths().filter((p) => p.startsWith("GET /api/jobs/")), learned, busy: panel.busy() };
        """,
    )
    assert shown == {
        "followed": ["GET /api/jobs/e1", "GET /api/jobs/l1"],
        "learned": [{"model": 1}],
        "busy": False,
    }


@needs_node
def test_a_training_of_train_that_runs_is_followed_by_the_panel_of_objects_only():
    """A detection job started in Models > Train shows on Label and keeps Learn disabled while it runs."""
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/api/families"] = [200, { families: [{ id: "f1", functionality: "detection" }] }];
        routes["/api/jobs?project"] = [200, { jobs: [{ id: "t1", kind: "ml_train", state: "running", params: { type: "detection" } }] }];
        routes["/api/jobs/t1"] = [200, { id: "t1", kind: "ml_train", state: "running", progress: { phase: "train", done: 1, total: 4 } }];
        const objects = await panelOf({ type: "detection", toTrain: true });
        const other = await panelOf({ projectId: "p2", type: "detection" });
        return { busy: objects.panel.busy(), disabled: objects.button.disabled, working: objects.panel.card.querySelector(".learn-working").hidden,
          otherBusy: other.panel.busy() };
        """,
    )
    assert shown == {"busy": True, "disabled": True, "working": False, "otherBusy": False}


@needs_node
def test_the_learn_panel_reads_the_models_state_when_it_is_created_so_the_button_is_right_on_opening():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/models"] = [200, { models: [card(1)], current: 1, state: state() }];
        const { button } = await panelOf();
        return [label(button), button.disabled, paths().some((p) => p.includes("/types/classification/models"))];
        """,
    )
    assert shown == ["ui.learn.button_again", False, True]


@needs_node
def test_label_relies_on_the_first_read_of_its_learn_panel():
    models = label_screen(
        f"await openLabel(labelRoutes({{ over: {FAMILIES} }}));\n"
        "return calls.filter((call) => call.url.endsWith('/types/classification/models')).length;"
    )
    assert models == 1


@needs_node
def test_the_learn_result_line_describes_the_current_version_not_the_newest():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const measured = { status: "measured", n: 20, auroc: { value: 0.9, low: 0.8, high: 0.95 } };
        routes["/models"] = [200, { models: [card(2), card(1, { measure: measured })], current: 1, state: state() }];
        const { panel } = await panelOf();
        const line = panel.card.querySelector(".learn-line").textContent;
        return [panel.latest().number, line.includes("ui.learn.result.measured_auroc"), line.includes("ui.learn.result.none")];
        """,
    )
    assert shown == [1, True, False]


@needs_node
def test_a_finished_learning_links_to_its_version_and_models_opens_its_card_in_versions():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/learn"] = [200, { id: "l1", kind: "learn_and_suggest", state: "queued" }];
        routes["/api/jobs/l1"] = [200, { id: "l1", kind: "learn_and_suggest", state: "done", result: { model: 3 } }];
        const opened = [];
        const learn = async (options) => {
          const { button } = await panelOf(options);
          button.click();
          await settle();
          const action = [...document.querySelectorAll("button")].find((b) => b.textContent === "ui.learn.see_version");
          action.click();
          action.remove();
        };
        await learn({ onOpenVersion: (number) => opened.push(number) });
        await learn({});
        return [opened, location.hash];
        """,
    )
    assert shown == [[3], "#/p/p1/models/versions?version=3"]
    train = read_static("js", "components", "train-panel.js")
    assert "onOpenVersion: (number) => ctx.openVersion(number)" in train  # Models shows it in Versions


@needs_node
def test_the_spoken_step_is_cleared_once_the_learning_ends():
    spoken = dom_run(
        MODULE,
        PANEL
        + """
        routes["/learn"] = [200, { id: "l1", kind: "learn_and_suggest", state: "queued" }];
        routes["/api/jobs/l1"] = [200, { id: "l1", kind: "learn_and_suggest", state: "done", result: { model: 3 } }];
        const { panel, button } = await panelOf({});
        const live = panel.card.querySelector("[role=status]");
        const heard = [];
        const write = Object.getOwnPropertyDescriptor(Node.prototype, "textContent").set;
        Object.defineProperty(live, "textContent", { get: () => live.childNodes.map((c) => c.textContent).join(""), set: (value) => { heard.push(value); write.call(live, value); } });
        button.click();
        await settle();
        return [heard.includes("ui.learn.phase.queued"), live.textContent];
        """,
    )
    assert spoken == [True, ""]


@needs_node
def test_the_learn_panel_checks_the_kind_before_it_calls_the_models_route():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/api/families"] = [200, { families: [{ id: "f1", functionality: "detection" }] }];
        const { button, reason } = await panelOf();
        return [paths().some((p) => p.includes("/models")), button.disabled, reason.textContent];
        """,
    )
    assert shown == [False, True, "ui.learn.reason.later"]


@needs_node
def test_the_header_learn_button_gives_the_reason_as_title_and_description():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const { button, reason } = await panelOf();
        const ready = [button.title, reason.hidden];
        const help = [(await panelOf({ projectId: "p3", multiLabel: true })).button.title];
        routes["/models"] = [200, { models: [], current: null, state: state({ can_learn: false, classes_ready: 1, per_class: { a: 9, b: 0 }, min_per_class: 2 }) }];
        const few = await panelOf({ projectId: "p2" });
        return { ready, help, described: few.button.getAttribute("aria-describedby") === few.reason.id, title: few.button.title, reason: [few.reason.textContent, few.reason.title], disabled: few.button.disabled };
        """,
    )
    assert shown["ready"] == ["ui.learn.help", True]
    assert shown["help"] == ["ui.learn.help_multi"]  # one, several or none: multi-label only
    assert shown["described"] is True and shown["disabled"] is True
    assert shown["title"] == "ui.learn.reason.few" and shown["reason"] == ["ui.learn.reason.few"] * 2


@needs_node
def test_label_says_beside_the_button_only_what_is_needed_as_its_goal_line_names_the_classes():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/models"] = [200, { models: [], current: null, state: state({ can_learn: false, classes_ready: 1, per_class: { a: 9, b: 0 }, min_per_class: 2 }) }];
        const { button, reason } = await panelOf({ goalLine: true });
        return [button.title, reason.textContent, reason.title];
        """,
    )
    assert shown == ["ui.learn.reason.few", "ui.learn.reason.few_unnamed", "ui.learn.reason.few"]


@needs_node
def test_data_opens_with_the_version_box_closed_while_label_opens_it_on_new_examples():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/models"] = [200, { models: [card(1)], current: null, state: state({ new_since_last: 4 }) }];
        const open = async (openFold) => (await panelOf({ fold: true, openFold })).panel.card.querySelector("details.learn-fold").open;
        return [await open(false), await open(true)];
        """,
    )
    assert shown == [False, True]
    assert "openFold: false," in read_static("js", "components", "data", "data-build.js")


def test_data_has_its_header_compacted_and_its_filters_behind_a_button():
    """The header of Data took rows above the images: the counts share the line of the title."""
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert '<header class="page-head page-head-actions data-head">' in page
    assert '<div class="data-title">' in page
    css = read_static("css", "data.css")
    assert ".library-bar[data-open] .library-controls { display: flex; }" in css
    assert "#select-all { margin-inline-start: auto; }" in css


@needs_node
def test_a_project_of_objects_says_nothing_wrong_while_its_versions_are_read():
    """It showed the label of a project with no version, then turned into Learn again."""
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/api/families"] = [200, { families: [{ id: "f1", functionality: "detection" }] }];
        routes["/models"] = [200, { models: [card(1)], current: null, state: state() }];
        const panel = mod.createLearnPanel({ projectId: "p1", type: "detection", toTrain: true, signal: new AbortController().signal });
        const button = panel.button.querySelector(".learn-button");
        const before = [label(button), button.title, button.disabled];
        await settle();
        return { before, after: label(button) };
        """,
    )
    assert shown["before"] == ["ui.loading", "", True]
    assert shown["after"] == "ui.learn.button_again"


@needs_node
def test_a_project_of_objects_opens_train_instead_of_asking_for_a_learning():
    """Boxes, polygons and masks learn in Models > Train; asking for a learning there failed."""
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/api/families"] = [200, { families: [{ id: "f1", functionality: "detection" }, { id: "f3", functionality: "segmentation" }] }];
        routes["/models"] = [200, { models: [card(1)], current: null, state: state() }];
        const { button, panel } = await panelOf({ type: "detection", toTrain: true });
        button.click();
        await settle();
        const shapes = await panelOf({ projectId: "p2", type: "segmentation", toTrain: true });
        routes["/models"] = [200, { models: [], current: null, state: state() }];
        const first = await panelOf({ projectId: "p3", type: "detection", toTrain: true });
        routes["/models"] = [200, { models: [card(1)], current: null, state: state() }];
        return { first: label(first.button), label: label(button), title: button.title, line: panel.card.querySelector(".learn-line").textContent,
          posted: paths().filter((p) => p.startsWith("POST")), hash: location.hash, shapes: [label(shapes.button), shapes.button.title] };
        """,
    )
    assert shown["first"] == "ui.learn.to_train" and shown["label"] == "ui.learn.button_again"
    assert shown["title"] == "ui.learn.to_train.help"
    assert shown["line"] == "" and shown["posted"] == []
    assert shown["hash"] == "#/p/p1/models/train"
    assert shown["shapes"] == ["ui.learn.button_again", "ui.learn.to_train_shapes.help"]
    assert "toTrain: isObjectType(project.type)" in read_data_page()


@needs_node
def test_the_failure_of_a_learning_can_be_closed():
    """The failure has a Close button and goes when the next learning starts."""
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/learn"] = [500, { code: "boom", params: {} }];
        const { button, panel } = await panelOf();
        button.click();
        await settle();
        const failure = panel.card.querySelector(".learn-failure");
        const before = [failure.hidden, failure.querySelector(".mono")?.textContent];
        failure.querySelector(".learn-failure-close").click();
        return [before, failure.hidden, failure.childNodes.length];
        """,
    )
    assert shown == [[False, "boom"], True, 0]


@needs_node
def test_a_learning_whose_family_is_not_installed_offers_install_in_place_of_retry():
    """With no family of the type installed, the failure offers Install for the recommended family."""
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const lacking = { status: "needs_extra", extra: "x", missing: ["m"], can_install: true };
        routes["/api/families"] = [200, { families: [{ id: "f1", functionality: "classification", recommended_for: ["cpu"], ...lacking }] }];
        routes["/learn"] = [500, { code: "family_not_installed", params: { family: "f1" } }];
        const { button, panel } = await panelOf();
        button.click();
        await settle();
        const failure = panel.card.querySelector(".learn-failure .card-actions");
        return [Boolean(failure.querySelector(".install-box")), [...failure.querySelectorAll("button")].filter((b) => !b.hidden).length];
        """,
    )
    assert shown == [True, 1]


@needs_node
def test_a_paused_learning_turns_learn_into_resume_and_start_over_learns_anew():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const job = (state, extra = {}) => ({ id: "l1", kind: "learn_and_suggest", state, params: { type: "classification" }, ...extra });
        routes["/api/jobs?project"] = [200, { jobs: [job("cancelled", { resumable: true })] }];
        routes["/api/jobs/l1/resume"] = [200, job("queued")];
        routes["/api/jobs/l1"] = [200, job("done", { result: { model: 1 } })];
        routes["/api/jobs/l2"] = [200, { ...job("done", { result: { model: 2 } }), id: "l2" }];
        routes["/learn"] = [200, { ...job("queued"), id: "l2" }];
        const told = [];
        const { button, reason, panel, learned } = await panelOf({ onPaused: (on) => told.push(on) });
        const restart = panel.button.querySelector(".learn-restart");
        const before = [label(button), reason.textContent, restart.hidden, restart.textContent];
        routes["/api/jobs?project"] = [200, { jobs: [job("done")] }];
        button.click();
        await settle();
        const resumed = [label(button), restart.hidden, learned.length];
        routes["/api/jobs?project"] = [200, { jobs: [job("cancelled", { resumable: true })] }];
        await panel.refresh();
        restart.click();
        await settle();
        return { before, resumed, told, posts: requests.filter((r) => r.method === "POST").map((r) => r.path), learned };
        """,
    )
    assert shown["before"] == ["ui.learn.resume", "ui.learn.resume_reason", False, "ui.learn.start_over"]
    assert shown["resumed"] == ["ui.learn.button", True, 1]
    assert shown["told"][:3] == [False, True, False]
    assert shown["posts"] == ["/api/jobs/l1/resume", "/api/projects/p1/types/classification/learn"]
    assert shown["learned"] == [{"model": 1}, {"model": 2}]


@needs_node
def test_a_learning_queued_elsewhere_replaces_the_offer_to_resume_an_older_run():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const job = (id, state, extra = {}) => ({ id, kind: "learn_and_suggest", state, params: { type: "classification" }, progress: { done: 0, total: 0 }, ...extra });
        routes["/api/jobs?project"] = [200, { jobs: [job("l1", "cancelled", { resumable: true })] }];
        routes["/api/jobs/l2"] = [200, job("l2", "running")];
        const { button, panel } = await panelOf();
        const before = [label(button), panel.busy()];
        routes["/api/jobs?project"] = [200, { jobs: [job("l2", "running"), job("l1", "cancelled", { resumable: true })] }];
        document.dispatchEvent(new CustomEvent("cl:queue"));
        await settle();
        return { before, after: [label(button), panel.busy()], posts: requests.filter((r) => r.method === "POST").length };
        """,
    )
    assert shown["before"] == ["ui.learn.resume", False]
    assert shown["after"][1] is True and shown["after"][0] != "ui.learn.resume"
    assert shown["posts"] == 0


@needs_node
def test_a_learning_with_nothing_new_asks_and_learns_again_on_purpose():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/learn"] = (request) => request.body.again ? [200, { id: "l1", kind: "learn_and_suggest", state: "queued" }] : [409, { code: "nothing_new", params: { model: 2 } }];
        routes["/api/jobs/l1"] = [200, { id: "l1", kind: "learn_and_suggest", state: "done", result: { model: 3 } }];
        const { button, learned } = await panelOf();
        button.click();
        await settle();
        const dialog = document.querySelector("dialog");
        const asked = dialog.textContent.includes("ui.learn.same.title");
        [...dialog.querySelector(".dialog-foot").querySelectorAll("button")].at(-1).click();
        await settle();
        return { asked, bodies: requests.filter((r) => r.method === "POST").map((r) => [r.body.consent, r.body.again]), learned };
        """,
    )
    assert shown["asked"] is True
    assert shown["bodies"] == [[False, False], [False, True]] and shown["learned"] == [{"model": 3}]


@needs_node
def test_the_learn_button_counts_the_normal_images_then_only_what_is_new():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        await english();
        routes["/classes"] = [200, { classes: [{ id: "a1", reserved: false }, { id: "n1", reserved: true }] }];
        routes["/models"] = [200, { models: [], current: null, state: state({ per_class: { n1: 7, a1: 2 }, min_classes: 1 }) }];
        const first = label((await panelOf({ type: "anomaly" })).button);
        routes["/models"] = [200, { models: [card(1)], current: 1, state: state({ per_class: { n1: 1 }, min_classes: 1 }) }];
        const again = label((await panelOf({ projectId: "p2", type: "anomaly" })).button);
        routes["/models"] = [200, { models: [card(1)], current: 1, state: state({ per_class: { n1: 4 }, min_classes: 1, new_since_last: 3 }) }];
        const fresh = label((await panelOf({ projectId: "p3", type: "anomaly" })).button);
        return [first, again, fresh];
        """,
    )
    first, again, fresh = shown
    assert "7" in first and "2" not in first
    assert again == "Learn again"  # nothing new since m1: no count and no version name
    assert fresh == "Learn again · 3 new"


@needs_node
def test_label_leaves_the_first_normal_images_to_its_goal_line_and_the_button_names_no_count_at_zero():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        await english();
        routes["/classes"] = [200, { classes: [{ id: "a1", reserved: false }, { id: "n1", reserved: true }] }];
        const first = state({ can_learn: false, reason: "need_normal", needed: 1, per_class: {}, min_classes: 1 });
        routes["/models"] = [200, { models: [], current: null, state: first }];
        const data = await panelOf({ type: "anomaly" });
        const labelScreen = await panelOf({ projectId: "p2", type: "anomaly", goalLine: true });
        const before = [label(data.button), data.reason.textContent, labelScreen.reason.hidden, labelScreen.button.title];
        const some = state({ can_learn: true, reason: "need_normal_for_suggestions", needed: 4, per_class: { n1: 1 }, min_classes: 1 });
        routes["/models"] = [200, { models: [], current: null, state: some }];
        const one = await panelOf({ projectId: "p3", type: "anomaly", goalLine: true });
        return [...before, label(one.button), one.reason.hidden, one.button.title, one.button.disabled];
        """,
    )
    assert shown[0] == "Learn from examples"
    assert shown[1] == "Label images as Normal to learn: the suggestions need 5 Normal images."
    assert shown[2] is True and shown[3].startswith("Label images as Normal to learn: the suggestions need 5")
    # with 1 Normal image: Learn works, the goal line keeps the one number, the button says it suggests nothing yet
    assert shown[4] == "Learn from 1 Normal image" and shown[5] is True and shown[7] is False
    assert shown[6].startswith(
        "Learning works now but suggests nothing yet: the suggestions need 5 Normal images"
    )


@needs_node
def test_the_learn_button_sends_nothing_while_a_value_of_the_choice_is_wrong():
    posts = dom_run(
        MODULE,
        PANEL
        + """
        let checked = 0;
        const { button } = await panelOf({ isReady: () => { checked += 1; return false; } });
        button.click();
        await settle();
        return [checked, requests.filter((r) => r.method === "POST").length];
        """,
    )
    assert posts == [1, 0]


def test_while_the_model_loads_after_its_weights_came_the_panel_counts_nothing():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        await english();
        const running = (done) => ({ id: "l1", kind: "learn_and_suggest", state: "running", params: { type: "classification" }, progress: { unit: "bytes", done, total: 100 } });
        routes["/api/jobs?project"] = [200, { jobs: [running(100)] }];
        routes["/api/jobs/l1"] = [200, running(100)];
        const { panel } = await panelOf();
        const shell = panel.card;
        return [shell.querySelector(".learn-title").textContent, shell.querySelector(".learn-numbers").textContent, shell.querySelector(".learn-bar").hidden];
        """,
    )
    assert shown == ["Loading the model", "", True]


@needs_node
def test_the_panel_of_models_uses_the_versions_the_page_read_instead_of_reading_them_again():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const known = { models: [card(1)], current: 1, state: state() };
        const { panel } = await panelOf({ known: () => known });
        const read = () => paths().filter((path) => path.endsWith("/models")).length;
        const first = read();
        panel.refresh();
        await settle();
        return [first, read(), panel.latest().number];
        """,
    )
    assert shown == [0, 0, 1]


@needs_node
def test_learn_button_says_loading_until_the_versions_are_read():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        await english();
        routes["/models"] = [200, { models: [card(1)], current: null, state: state() }];
        const made = mod.createLearnPanel({ projectId: "p1", type: "classification", signal: new AbortController().signal });
        document.body.append(made.button, made.card);
        const button = made.button.querySelector(".learn-button");
        const before = [label(button), button.disabled, button.title];
        await settle();
        return [before, label(button), button.title !== ""];
        """,
    )
    assert shown[0] == ["Loading…", True, ""]  # no help that could be wrong while the versions are read
    assert shown[1:] == ["Learn again", True]


@needs_node
def test_many_unlabeled_images_are_said_before_the_learning_starts_and_a_running_one_can_be_canceled():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        await english();
        routes["/labels/summary"] = [200, { unlabeled: 947 }];
        const many = await panelOf();
        routes["/labels/summary"] = [200, { unlabeled: 12 }];
        const few = await panelOf({ projectId: "p2" });
        const stops = many.panel.card.querySelectorAll(".learn-stops button").map((button) => button.textContent);
        return { many: many.reason.textContent, hidden: few.reason.hidden, stops };
        """,
    )
    assert "947" in shown["many"] and "one by one" in shown["many"] and "take a while" in shown["many"]
    assert shown["hidden"] is True
    assert shown["stops"] == ["Pause", "Cancel"]
    for language in ("en", "pt"):
        assert "{count}" in texts(language)["ui.learn.many_images"]


@needs_node
def test_each_refresh_reads_the_label_summary_once_for_the_new_images_and_the_unlabeled_ones():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        routes["/models"] = [200, { models: [card(1, { type: "classification", artefact: { kind: "head" } })], current: 1, state: state() }];
        routes["/labels/summary"] = [200, { unlabeled: 5, suggestions: { unseen: 3 } }];
        routes["/api/projects/p1/classes"] = [200, {}];
        const reads = () => requests.filter((r) => r.path.endsWith("/labels/summary")).length;
        const { panel } = await panelOf();
        const opened = reads();
        await (await import("""
        + json.dumps(STATIC_DIR.joinpath("js", "shell", "api.js").as_uri())
        + """)).api("/api/projects/p1/classes", { method: "POST", body: {} });
        await panel.refresh();
        await settle();
        return [opened, reads()];
        """,
    )
    assert shown == [1, 2]  # one reading gives both counts on opening, and one more after a change
