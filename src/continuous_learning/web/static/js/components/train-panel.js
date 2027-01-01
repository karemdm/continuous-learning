/**
 * Models > Train: the picker on the left and, on the right, what this run will use (the examples per class, what it is
 * measured on) with the button that starts it; below, the run that is going on with its live charts.
 *
 * A family that learns from the examples (memory) starts the same "learn and suggest" job as Label and Data, with the
 * choices made here. A fine-tuning family starts `POST .../train`; the first time the weights are not downloaded
 * the server asks for consent, and the dialog says the size, the licence and where they are kept. Nothing is promoted
 * here: a version only becomes the one that keeps the suggestions when a person makes it current in Versions; until
 * then the newest version writes them, as in the memory families.
 * @module components/train-panel
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { sectionHref } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { BOXES_UNIT, OBJECTS_UNIT, deviceKind, licenceName, runsAsTraining, secondsLeft, variantLabel } from "../shell/families.js";
import { formatDuration, formatList, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { requestFilter } from "../shell/image-filter.js";
import { cancelJob, findPausedJob, keepBestEpoch, pollJob, resumeJob } from "../shell/poll.js";
import { estimateSeconds, pastRate } from "../shell/train-estimate.js";
import { readQuery } from "../shell/routes.js";
import { showToast } from "../shell/toast.js";
import { ANOMALY, CLASSIFICATION, SHAPE_TYPES, isObjectType, typePath } from "../shell/types.js";
import { createAutoLearnRow } from "./auto-learn-row.js";
import { examplesList } from "./example-chips.js";
import { createGoalLine } from "./goal-status.js";
import { createLikelyNote, latestChoice } from "./likely-choice.js";
import { askConsent } from "./learn-consent.js";
import { againEffect, againLabel } from "./learn-texts.js";
import { createLearnPanel } from "./learn-panel.js";
import { createModelPicker } from "./model-picker.js";
import { reserveHref, reserveLink } from "./reserve-link.js";
import { runReason } from "./run-cells.js";
import { drawRunDetail, isBoxRun, stepStatus } from "./run-detail.js";
import { briefHelp, briefText, createTrainBrief, startsBrief } from "./train-brief.js";
import { placeChoice, saveLastRun, saveTrainChoice, startParams, startQuery } from "./train-choice.js";


const TRAINING = "ml_train";  // the kind of a training job
const MEMORY_FIELDS = ["head", "no_orientation", "symmetries"];

/** The texts of the side column for each unit of the examples: a title, the empty sentence, the count and the button. */
const EXAMPLE_WORDS = { title: "ui.models.train.examples", none: "ui.models.train.no_examples", count: "ui.models.train.example_count", start: "ui.models.train.start" };
const BOX_WORDS = { title: "ui.models.train.boxes", none: "ui.models.train.no_boxes", none_open: "ui.models.train.no_boxes_complete", count: "ui.models.train.box_count", trained: "ui.models.train.box_trained", start: "ui.models.train.start_boxes" };
const OBJECT_WORDS = { title: "ui.models.train.objects", none: "ui.models.train.no_objects", none_open: "ui.models.train.no_objects_complete", count: "ui.models.train.object_count", start: "ui.models.train.start_objects" };

/**
 * Keep the choice of a run that starts: Train opens on it next time, and the Learn button of Data and Label uses it
 * when the family learns with that button. Browsing the picker keeps nothing.
 * @param {Object} s - the state of the panel.
 */
function rememberRun(s) {
  const choice = s.picker.choice();
  saveLastRun(s.project.id, s.project.type, choice);
  if (!runsAsTraining(s.picker.family())) {
    saveTrainChoice(s.project.id, s.project.type, choice);
  }
}

/**
 * Remember that the person started a learning on this page: the short start stays while it runs (only a job that
 * was going when the page opened shows the chooser), and the choice is kept for the next time.
 * @param {Object} s - the state of the panel (`started`).
 */
function startedHere(s) {
  s.started = true;
  rememberRun(s);
}

/**
 * Draw the panel again after the choice changed and, for the anomaly type, read the learn state for the family
 * chosen (the Normal images it needs depend on it).
 * @param {Object} s - the state of the panel (`asked`: the family the learn state was last read for).
 */
function followChoice(s) {
  paint(s);
  const id = s.picker.family()?.id ?? null;
  if (s.project.type === ANOMALY && s.learn && id !== s.asked) {
    s.asked = id;
    s.learn.refresh();
  }
}

/**
 * Create the panel.
 * @param {Object} ctx - what the page knows.
 * @param {{id: string, type: string, typeList: Array<Object>, classes: Array<Object>}} ctx.project - the project,
 *   its types and the one worked on.
 * @param {string} ctx.base - the type path of the API.
 * @param {Array<Object>} ctx.families - the family catalogue.
 * @param {Object} ctx.devices - the answer of `GET /api/devices`.
 * @param {Function} ctx.info - gives the last `{models, state}` of the type.
 * @param {number|null} ctx.unlabeled - the images nobody labeled (`labels/summary`), or null when unknown.
 * @param {Object|null} ctx.reference - the reference summary of the labels (`total`, `per_class`).
 * @param {number} ctx.inProgress - the images In progress (boxes, not complete): detection training leaves them out.
 * @param {AbortSignal} ctx.signal - aborted when the page is left.
 * @param {Object} ctx.feed - the runs feed.
 * @param {Function} ctx.reload - read the versions and the runs again.
 * @param {Function} ctx.openRuns - go to the Runs tab.
 * @returns {{element: HTMLElement, repaint: Function, adopt: Function}} the panel, a function that reads the examples
 *   again and draws it (`repaint(summary)` draws the goal note again too), and `adopt(job)`: follow a training job that was started before or elsewhere (the page was
 *   reloaded, the person came back to Models, the terminal queued it) so the card, the button and the versions behave
 *   as if it started here.
 */
export function createTrainPanel(ctx) {
  const s = createState(ctx);
  s.picker = createModelPicker({ type: s.project.type, families: ctx.families, state: ctx.info().state, kind: deviceKind(s.device, s.auto), onChange: () => followChoice(s), onInstalled: ctx.restart, signal: ctx.signal, query: startQuery(s.project), params: startParams(s.project), onPlace: (choice) => placeChoice(s.project.id, choice) });
  s.learn = createLearnPanel({
    projectId: s.project.id,
    type: s.project.type,
    multiLabel: s.project.multi_label === true,
    signal: s.signal,
    onLearned: () => ctx.reload(),
    onStarted: () => startedHere(s),
    onOpenVersion: (number) => ctx.openVersion(number),
    getBlock: () => (s.picker.family() === null ? t("ui.models.picker.none_usable") : ""),
    primary: true,
    compact: true,
    autoLearn: true,
    getOptions: () => learnOptions(s),
    isReady: () => s.picker.valid(),
    known: ctx.info,
    knownUnlabeled: () => ctx.unlabeled,
    families: ctx.families,
  });
  buildElements(s);
  s.feed.subscribe(() => feedChanged(s));
  paint(s);
  readPaused(s);
  return {
    element: s.element,
    repaint: (summary) => repaint(s, summary),
    adopt: (job) => (s.queued || s.watched === job.id ? Promise.resolve() : follow(s, job)),
  };
}

/**
 * Make the state of the panel.
 * @param {Object} ctx - what the page knows.
 * @returns {Object} the state: `watched` is the job id of the training started here (its card stays after it ended),
 *   `started` tells that the person started a learning or a training on this page.
 */
function createState(ctx) {
  const { project, base, signal, feed, devices } = ctx;
  return { ctx, project, base, signal, feed, devices, auto: devices.auto, usable: devices.ml_python.ok, device: "auto", watched: null, stopWatching: null, failure: "", failedShown: null, queued: false, started: false, view: { open: false }, asked: null, learn: null, paused: null, runsKey: "" };
}

/**
 * Give the fields of a learning of a memory family from the choice of the picker.
 * @param {Object} s - the state of the panel.
 * @returns {Object} the body fields of `POST .../learn`.
 */
function learnOptions(s) {
  const choice = s.picker.choice();
  const values = Object.fromEntries(Object.entries({ ...choice.defaults, ...choice.params }).filter(([name]) => MEMORY_FIELDS.includes(name)));
  return { family: choice.family ?? undefined, variant: choice.variant, device: s.device, params: s.project.type === ANOMALY ? choice.params : undefined, head: values.head ?? "auto", no_orientation: values.no_orientation ?? false, symmetries: values.symmetries ?? 4 };
}

/**
 * Build the elements of the panel into its state.
 * @param {Object} s - the state of the panel.
 */
function buildElements(s) {
  const { project, ctx } = s;
  s.memoryHost = el("div", { class: "train-learn" }, s.learn.card);
  s.examples = el("div", { class: "side-block" });
  s.reference = el("p", { class: "muted" });
  s.leftOut = el("p", { class: "muted", hidden: true });
  s.minimum = el("p", { class: "muted", hidden: true });
  s.goal = createGoalLine(project, { className: "train-goal" });  // a quiet note, never a block on Start
  s.goal.refresh();
  s.likely = createLikelyNote(project.id, project.type);  // the Likely level chosen in Evaluate for the next round
  s.consent = el("p", { class: "muted" });
  s.start = el("button", { type: "button", class: "btn btn-primary", id: "train-start", onclick: () => (resumes(s) ? resume(s) : train(s, false)) }, icon("sparkle"), el("span"));
  s.restart = el("button", { type: "button", class: "btn btn-secondary", id: "train-restart", hidden: true, onclick: () => train(s, false) }, el("span"));
  s.error = el("p", { class: "field-error", role: "alert" });
  s.workingText = el("p", { class: "muted", role: "status" });
  s.workingHint = el("p", { class: "muted", hidden: true });
  s.workingCancel = el("button", { type: "button", class: "btn btn-secondary", onclick: () => s.workingJob && cancel(s, s.workingJob) });
  s.workingKeep = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => s.workingJob && keepBest(s, s.workingJob) });
  s.working = el("div", { class: "train-working", hidden: true }, s.workingText, s.workingHint, s.workingCancel, s.workingKeep);
  s.problem = el("div", { class: "notice notice-warn", hidden: true }, el("p", { role: "alert" }));
  s.examplesTitle = el("h3", { class: "side-label", text: t("ui.models.train.examples") });
  // a type of boxes trains in a job: its "Learn again on its own" row lives here, outside the card of the memory families
  s.boxAuto = isObjectType(project.type) ? createAutoLearnRow({ base: typePath(project.id, project.type), signal: s.signal, onSaved: () => ctx.reload(), onOpenVersions: (number) => ctx.openVersion(number), onLearnOnce: () => train(s, false), images: true }) : null;  // the other types have the row of their own card
  s.pace = el("p", { class: "muted field-help", id: "train-pace", hidden: true });
  const side = el("aside", { class: "train-side", "aria-labelledby": "train-side-title" }, el("h2", { id: "train-side-title", text: t("ui.models.train.this_run") }), s.problem, s.examplesTitle, s.examples, s.reference, s.leftOut, s.minimum, s.likely.element, s.goal.element, s.pace, s.consent, s.memoryHost, s.boxAuto?.element, el("div", { class: "side-actions" }, s.working, s.start, s.restart, s.learn.button, s.error));
  s.run = el("section", { class: "train-run", "aria-live": "polite" });
  s.layout = el("div", { class: "train-layout" }, s.picker.element, side);
  // a project with no image has nothing to learn from: the empty state of the other tabs, not a card of zeros
  s.noImages = el("section", { class: "empty", hidden: true }, el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("image")), el("h2", { text: t("ui.label.no_images_title") }), el("p", { text: t("ui.models.train.no_images") }), el("a", { class: "btn btn-primary", href: sectionHref("data"), text: t("ui.models.train.go_import") }));
  s.element = el("div", { class: "train" }, s.noImages, s.layout, s.run);
  s.brief = createTrainBrief({ projectId: project.id, onOpen: () => showBrief(s, false) });
  side.firstElementChild.after(s.brief.element);
  showBrief(s, s.picker.family() !== null && startsBrief(project.id, ctx.info().models ?? [], readQuery(window.location.hash)));
}

/**
 * Start Train short (the sentence and the Learn button first, the chooser closed) or show the full chooser, with the
 * button back at the end of the side column.
 * @param {Object} s - the state of the panel.
 * @param {boolean} brief - true for the short start.
 */
function showBrief(s, brief) {
  const actions = s.layout.querySelector(".side-actions");
  s.layout.classList.toggle("is-brief", brief);
  s.brief.element.hidden = !brief;
  if (brief) {
    s.brief.element.after(actions);
  } else {
    actions.parentElement.append(actions);
  }
}

/**
 * Read the examples again and draw the panel.
 * @param {Object} s - the state of the panel.
 * @param {Object|null} [summary] - the summary of the labels read after the numbers of the project changed (an import
 *   ended): the goal note is drawn again from it.
 */
function repaint(s, summary = null) {
  s.learn.refresh();
  if (summary !== null) {
    s.goal.refresh(summary);
  }
  paint(s);
}

/**
 * Say how long a training may take, from the earlier trainings of this project with the same family and variant on
 * the device the server picks.
 * @param {Object} s - the state of the panel.
 * @param {number} images - the images (or examples) the run will learn from.
 */
function drawPace(s, images) {
  const { picker, pace, auto } = s;
  const family = picker.family();
  const kind = deviceKind(s.device, auto);
  const choice = picker.choice();
  const epochs = Number(choice.params.epochs ?? choice.defaults.epochs ?? 0);
  const rate = fine(s) ? pastRate(s.feed.runs(), { family: family?.id ?? null, variant: choice.variant, kind, auto }) : null;
  const seconds = estimateSeconds(rate, images, epochs);
  pace.textContent = seconds !== null ? t("ui.models.train.estimate", { duration: formatDuration(seconds) }) : "";
  pace.hidden = pace.textContent === "";
}

/**
 * Say whether the chosen family runs as a training job with its own run card (fine-tuning, or a detection family
 * whose learning runs in a worker, such as matching by example) or learns at once.
 * @param {Object} s - the state of the panel.
 * @returns {boolean} true for a family that runs as a training job.
 */
function fine(s) {
  return runsAsTraining(s.picker.family());
}

/**
 * Find the run to show: the one started here, else the one running, else the newest started here.
 * @param {Object} s - the state of the panel.
 * @returns {Object|null} a run of the feed.
 */
function shownRun(s) {
  // a learning from examples has its own card; a training still in the queue has no run to draw yet
  const runs = s.feed.runs().filter((item) => item.kind !== "memory" && item.state !== "queued");
  return runs.find((item) => item.job === s.watched) ?? runs.find((item) => item.state === "running") ?? null;
}

/**
 * Say why there is nothing to learn from yet. Boxes of an image still In progress are not examples, so a person who
 * drew some is told to mark the image Complete, never that there are no boxes.
 * @param {Object} s - the state of the panel.
 * @param {Object} words - the keys of the unit (`none`, and `none_open` for the types of boxes).
 * @returns {string} the sentence.
 */
function noExamples(s, words) {
  if (s.ctx.images === 0) {
    return t("ui.models.train.no_images");
  }
  return t(words.none_open && s.ctx.inProgress > 0 ? words.none_open : words.none);
}

/**
 * Open Data on the images In progress (detection training leaves them out).
 * @param {Object} s - the state of the panel.
 */
function showInProgress(s) {
  requestFilter(s.project.id, { kind: "status", classIds: [], status: ["in_progress"] });
  window.location.hash = `#/p/${s.project.id}/data`;
}

/**
 * Name the classes that have examples but no image kept to measure: the version cannot measure them, so it gets no
 * headline number until some are reserved.
 * @param {Array<{id: string, name: string}>} classes - the classes of the type.
 * @param {Object} examples - the examples per class id.
 * @param {Object} [reference] - the images kept to measure per class id.
 * @returns {Array<string>} the names, in the order of the classes.
 */
export function classesNotKept(classes, examples, reference = {}) {
  return classes.filter((item) => (examples?.[item.id] ?? 0) > 0 && (reference?.[item.id] ?? 0) === 0).map((item) => item.name);
}

/**
 * Draw the examples the run learns from (once a version exists, then what learning again changes), the line of
 * the reference and the images left out.
 * @param {Object} s - the state of the panel.
 * @param {Object} state - the learn state of the type.
 * @param {Object} words - the text keys of the unit (examples, boxes or objects).
 * @param {boolean} boxes - the examples are objects drawn on images.
 * @param {number} total - the examples.
 */
function paintExamples(s, state, words, boxes, total) {
  const { examples, ctx } = s;
  s.examplesTitle.textContent = t(words.title);
  examples.replaceChildren(total > 0 ? examplesList(s.project.classes, state.per_class) : el("p", { class: "muted" }, noExamples(s, words), ...(ctx.images === 0 ? [" ", el("a", { class: "btn-link hit", href: sectionHref("data"), text: t("ui.models.train.go_import") })] : [])));
  examples.prepend(el("p", { class: "side-count", text: t(words.count, { count: total, shown: formatNumber(total), images: formatNumber(state.support) }) }));
  if (fine(s) && state.latest !== null) {
    const again = boxes ? t("ui.models.train.again_images", { count: state.new_since_last, model: state.latest }) : t("ui.learn.again.text", { count: state.new_since_last, model: state.latest });
    const since = state.new_since_last > 0 ? again : t(boxes ? "ui.models.train.again_none_images" : "ui.learn.again.none", { model: state.latest });
    examples.append(el("p", { class: "muted", text: `${since} ${againEffect(state.latest, ctx.info().current ?? null, ctx.info().suggesting ?? null)}` }));
  }
  const ref = ctx.reference;
  const missing = ref && ref.total > 0 ? classesNotKept(s.project.classes, state.per_class, ref.per_class) : [];
  const gap = missing.length > 0 ? [" ", t("ui.models.train.reference_missing", { count: missing.length, classes: formatList(missing) }), " ", reserveLink()] : [];
  s.reference.replaceChildren(...(ctx.images === 0 ? [] : ref && ref.total > 0 ? [referenceText(s, state, ref), ...gap] : [t("ui.models.train.no_reference"), " ", reserveLink()]));
  s.leftOut.hidden = !(ctx.inProgress > 0);
  s.leftOut.replaceChildren(t("ui.models.train.in_progress", { count: ctx.inProgress, shown: formatNumber(ctx.inProgress) }), " ", el("button", { type: "button", class: "btn btn-link btn-sm", text: t("ui.models.train.in_progress_show"), onclick: () => showInProgress(s) }));
}

/**
 * Say how many images kept to measure the run is measured on. A family that makes masks from the boxes of a
 * detection version is measured only where that version answered: it answers nothing on its own examples, so the
 * images kept to measure that teach it are named with the reason before learning.
 * @param {Object} s - the state of the panel.
 * @param {Object} state - the learn state of the type (`derived`: `{model, reference, answered}` for polygons and masks).
 * @param {{total: number}} ref - the images kept to measure.
 * @returns {string} the sentence.
 */
function referenceText(s, state, ref) {
  const derived = s.picker.family()?.approach === "derived" ? state.derived : null;
  if (!derived || derived.answered === undefined || derived.answered >= ref.total) {
    return t("ui.models.train.reference", { count: ref.total, shown: formatNumber(ref.total) });
  }
  const missing = ref.total - derived.answered;
  return t("ui.models.train.reference_derived", { count: missing, shown: formatNumber(derived.answered), total: formatNumber(ref.total), missing: formatNumber(missing), model: derived.model });
}

/**
 * Count the objects a family learns from and name the classes it leaves out: a family that asks for a minimum of
 * objects per class trains only the classes that reach it.
 * @param {Object} s - the state of the panel (`minimum` is the line that names the classes left out).
 * @param {Object|null} family - the family chosen (`needs.min_per_class`), or null for a type that names no minimum.
 * @param {Object} perClass - the objects of each class id.
 * @param {number} total - every object of every class.
 * @returns {number} the objects of the classes that train.
 */
function paintMinimum(s, family, perClass, total) {
  const needed = family?.needs?.min_per_class ?? 1;
  const below = needed > 1 && fine(s) ? Object.entries(perClass).filter(([, count]) => count > 0 && count < needed) : [];
  s.minimum.hidden = below.length === 0;
  s.minimum.textContent = below.length === 0 ? "" : t("ui.models.train.below_minimum", { count: below.length, shown: formatNumber(below.length), minimum: formatNumber(needed) });
  return total - below.reduce((sum, [, count]) => sum + count, 0);
}

/**
 * Draw the side column and the run card.
 * @param {Object} s - the state of the panel.
 */
function paint(s) {
  const { learn, start, devices, memoryHost } = s;
  const { state } = s.ctx.info();
  const family = s.picker.family();
  const shapes = state.unit === OBJECTS_UNIT;
  const boxes = state.unit === BOXES_UNIT || shapes;  // the examples are objects drawn on images
  const perClass = Object.values(state.per_class).reduce((sum, count) => sum + count, 0);
  const total = boxes ? perClass : state.support;  // an image of a multi-label set counts once, not once per class
  const words = shapes ? OBJECT_WORDS : boxes ? BOX_WORDS : EXAMPLE_WORDS;
  paintExamples(s, state, words, boxes, total);
  const trained = paintMinimum(s, state.unit === BOXES_UNIT ? family : null, state.per_class, total);  // masks name no minimum here
  // the brief names what the run learns from, as the button does: without the boxes of the classes left out
  const examples = trained < total ? t(words.trained, { count: trained, shown: formatNumber(trained) }) : t(words.count, { count: total, shown: formatNumber(total), images: formatNumber(state.support) });
  s.brief.text.textContent = briefText({ family, variant: s.picker.choice().variant, families: s.ctx.families, examples, recommended: (family?.recommended_for ?? []).includes(deviceKind(s.device, s.auto)) });
  s.brief.text.title = briefHelp({ family, variant: s.picker.choice().variant, families: s.ctx.families });
  const chosen = boxes ? null : latestChoice(s.ctx.info().models);
  s.likely.show(chosen?.model ?? null, chosen?.choice);
  s.problem.hidden = s.usable;
  if (!s.usable) {
    s.problem.firstElementChild.textContent = codeText(devices.ml_python.error_code ?? "ml_python_unavailable", devices.ml_python.error_params ?? {});
  }
  const weights = family?.variants.find((item) => item.id === s.picker.choice().variant)?.weights;
  // the notice of the first download goes once the weights of the size chosen are on disk
  s.consent.textContent = family && family.variants.length > 0 && family.licence?.weights !== "none" && weights?.cached !== true ? t("ui.models.train.consent", { licence: licenceName(family.licence?.weights), code: licenceName(family.licence?.code) }) : "";
  const going = s.queued || Boolean(s.learn.running) || s.feed.runs().some((item) => item.state === "running");
  if (going && !s.started && s.layout.classList.contains("is-brief")) {
    showBrief(s, false);  // a job was going when the page opened: the page keeps the layout of every project, with the chooser
  }
  const blocked = !s.usable || family === null || going;
  s.noImages.hidden = s.ctx.images !== 0 || going;
  s.layout.hidden = !s.noImages.hidden;
  s.run.hidden = !s.noImages.hidden;
  memoryHost.hidden = fine(s);
  // a training run has its own "Learn again on its own" row: the card of the memory families (with its own row) stays out of the page
  if (fine(s) === memoryHost.contains(learn.card)) {
    memoryHost.replaceChildren(...(fine(s) ? [] : [learn.card]));
  }
  start.hidden = !fine(s);
  learn.button.hidden = fine(s);
  start.disabled = blocked || (total === 0 && !resumes(s));  // nothing to learn from: no weights question, the card says why
  start.title = total === 0 ? noExamples(s, words) : "";
  start.querySelector("span").textContent = startText(s, family, words, trained);
  paintResume(s, blocked || total === 0);
  drawPace(s, boxes ? state.support : total);
  s.boxAuto?.update(boxes && fine(s) && state.auto ? { ...state.auto, first: state.latest == null } : null);
  s.boxAuto?.refreshTexts();
  learn.refreshTexts();
  s.error.textContent = s.failure;
  paintRun(s);
}

/**
 * Tell whether the Train button resumes a paused training: one of the type can go on and none runs or waits.
 * @param {Object} s - the state of the panel.
 * @returns {boolean} true while Resume is the action of the button.
 */
function resumes(s) {
  const going = s.queued || s.feed.runs().some((item) => item.state === "running" || item.state === "queued");
  return fine(s) && s.paused !== null && !going;
}

/**
 * Draw Train as Resume of the paused training, with Start over beside it, like the Learn panel does.
 * @param {Object} s - the state of the panel.
 * @param {boolean} blocked - a new training cannot start now (no family, no examples, or one is going).
 */
function paintResume(s, blocked) {
  const { start, restart } = s;
  restart.hidden = !resumes(s);
  if (!resumes(s)) {
    return;
  }
  start.querySelector("span").textContent = t("ui.learn.resume");
  start.title = t("ui.learn.resume_reason");
  start.disabled = !s.usable;
  restart.querySelector("span").textContent = t("ui.learn.start_over");
  restart.title = t("ui.learn.start_over_help");
  restart.disabled = blocked;
}

/**
 * Read the paused training of the type (the same rule as Overview and Label), choose its family and size the first
 * time, and draw the panel again when the answer changed.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when the panel shows the answer.
 */
async function readPaused(s) {
  const found = await findPausedJob(s.project.id, (job) => job.kind === TRAINING && job.params?.type === s.project.type);
  if (s.signal.aborted || found?.id === s.paused?.id) {
    return;
  }
  s.paused = found;
  if (found !== null && !s.started && found.params.family) {
    s.picker.select(found.params.family, found.params.variant ?? "");
  }
  paint(s);
}

/**
 * Draw the run again when the runs feed changed, and read the paused training again when a run changed its state.
 * @param {Object} s - the state of the panel.
 */
function feedChanged(s) {
  paintRun(s);
  const key = s.feed.runs().map((item) => `${item.job}:${item.state}`).join();
  if (key !== s.runsKey) {
    s.runsKey = key;
    readPaused(s);
  }
}

/**
 * Resume the paused training where it stopped and follow it as one started here; a refusal (it can no longer go on)
 * shows as a toast and the panel reads the jobs again.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when the training ended or was refused.
 */
async function resume(s) {
  const { paused } = s;
  Object.assign(s, { queued: true, started: true, paused: null, failure: "" });
  paint(s);
  try {
    await follow(s, await resumeJob(paused.id));
  } catch (cause) {
    s.queued = false;  // the request already said why
    await readPaused(s);
  }
}

/**
 * Word the Train button as the learn button of Data: the examples before the first version, "Learn again" after. A
 * derived family learns nothing from the examples (they only give the classes and the measure), so its button says
 * what it makes and from which version.
 * @param {Object} s - the state of the panel.
 * @param {Object|null} family - the family chosen.
 * @param {Object} words - the words of the unit of the examples.
 * @param {number} total - the examples counted.
 * @returns {string} the text of the button.
 */
function startText(s, family, words, total) {
  if (family?.approach !== "derived") {
    const { latest, new_since_last: fresh } = s.ctx.info().state;
    return latest == null ? t(words.start, { count: total, shown: formatNumber(total) }) : againLabel(fresh ?? 0);
  }
  if (words === OBJECT_WORDS) {
    return t("ui.models.train.start_derived_masks");
  }
  const model = s.ctx.info().state.derived?.model;
  return model != null ? t("ui.models.train.start_derived_boxes", { model }) : t("ui.models.train.start_derived_boxes_source");
}

/**
 * Say that no run goes on, in the words of the family (a training has charts, a learning by example has none, a
 * derived family trains nothing), with a link to every run when there is one.
 * @param {Object} s - the state of the panel.
 * @returns {HTMLElement[]} the sentence and the link.
 */
function emptyRun(s) {
  const runs = s.feed.runs();
  const others = runs.filter((item) => item.family !== s.picker.family()?.id).length;
  const own = { derived: "ui.models.train.run_empty_derived", finetune: "ui.models.train.run_empty" }[s.picker.family()?.approach] ?? "ui.models.train.run_empty_learn";
  const text = others > 0 && others === runs.length ? t("ui.models.train.run_empty_others", { count: others, n: others }) : t(own);
  const sentence = el("p", { class: "muted", text });
  if (runs.length === 0) {  // the Runs tab would be empty too
    return [sentence];
  }
  return [sentence, el("button", { type: "button", class: "btn btn-link", text: t("ui.models.train.all_runs"), onclick: () => s.ctx.openRuns() })];
}

/**
 * Write how far a running training is and how to make it end sooner: after the first epoch, the time left measured
 * from the epochs done, and why it runs more epochs than asked when a small project needs more steps.
 * @param {Object} run - the running run (`history`, `epochs`, `params`, `started`, `step`).
 * @param {number} now - the time now in milliseconds.
 * @param {boolean} canKeep - the run offers "Stop and keep the best epoch".
 * @param {Object|null} [family] - the family of the run: a fine-tuning names no step (its card has none).
 * @returns {{status: string, hint: string}} the status line and the hint ("" before the first epoch and once the last
 *   one is done).
 */
export function workingWords(run, now, canKeep, family = null) {
  const history = run.history ?? [];
  if (typeof run.step === "string" && history.length === 0 && isBoxRun(run, family)) {
    return { status: stepStatus(run), hint: "" };
  }
  if (history.length === 0) {
    return { status: t("ui.models.run.preparing"), hint: "" };
  }
  const total = Number(run.epochs ?? run.params?.epochs ?? 0) || history.length;
  if (history.length >= total) {
    return { status: t("ui.models.run.finishing"), hint: "" };  // the last epoch is done: nothing left to shorten
  }
  const asked = Number(run.params?.epochs ?? 0);
  const extended = asked > 0 && total > asked;
  const left = secondsLeft(run, now);
  const status = [
    t("ui.models.train.working", { done: history.length + 1, total }),
    extended ? t("ui.models.train.working_asked", { asked }) : "",
    left !== null && left > 0 ? t("ui.models.train.working_left", { time: formatDuration(left) }) : "",
  ].filter(Boolean).join(" ");
  const hint = canKeep ? "ui.models.train.sooner_keep" : extended ? "ui.models.train.sooner_size" : "ui.models.train.sooner";
  return { status, hint: t(hint) };
}

/**
 * Say, next to the Train button, that a training goes on, how far it is and offer Pause there (the card with the
 * curves is further down the page); while it waits in the queue, offer Remove from queue. The estimate made before
 * the start is hidden while a run goes on.
 * @param {Object} s - the state of the panel.
 * @param {Object|null} found - the run on show.
 */
function paintWorking(s, found) {
  const running = found !== null && found.state === "running";
  // a learning by example says its step on its own card: the row would say it a second time
  const byExample = found !== null && !runsAsTraining(s.ctx.families.find((item) => item.id === found.family));
  s.working.hidden = byExample || !(running || (s.queued && found === null));
  s.pace.hidden = running || s.pace.textContent === "";  // the row of the run says the time left: no estimate beside it
  s.workingJob = running ? found.job : s.watched;
  s.workingCancel.hidden = s.workingJob === null;
  s.workingCancel.disabled = false;
  s.workingKeep.hidden = true;
  s.workingHint.hidden = true;
  if (!running) {
    s.workingText.textContent = t("ui.models.train.queued");
    s.workingCancel.replaceChildren(icon("stop"), el("span", { text: t("ui.models.run.remove_queue") }));
    return;
  }
  const history = found.history ?? [];
  const stopping = found.cancel_requested === true;
  s.workingCancel.disabled = stopping;
  s.workingCancel.replaceChildren(icon("pause"), el("span", { text: t(stopping ? "ui.models.run.pausing" : "ui.models.run.pause") }));
  // once an epoch was checked, a fine-tuning of classes can end there and keep its best epoch
  const family = s.ctx.families.find((item) => item.id === found.family);
  const keeping = s.keptJob === found.job;
  s.workingKeep.hidden = !(history.length > 0 && family?.functionality === CLASSIFICATION && runsAsTraining(family));
  const words = workingWords(found, Date.now(), !s.workingKeep.hidden, family);
  s.workingText.textContent = words.status;
  s.workingHint.textContent = stopping ? "" : words.hint;
  s.workingHint.hidden = s.workingHint.textContent === "";
  s.workingKeep.disabled = stopping || keeping;
  s.workingKeep.textContent = t(keeping ? "ui.models.run.stopping" : "ui.models.run.keep_best");
}

/**
 * Give the words of a learning: a fine-tuning trains, a family that learns by example learns (it trains nothing).
 * @param {Object|null|undefined} family - the family chosen or of the run.
 * @returns {{title: string, consent: string}} the keys of the title of the run card and of the download button.
 */
export function learnWords(family) {
  if (family?.approach === "finetune") {
    return { title: "ui.models.train.run_title", consent: "ui.models.train.consent_accept" };
  }
  return { title: "ui.models.train.run_title_learn", consent: "ui.learn.consent.accept" };
}

/**
 * Draw the card of the run that goes on, or the sentence that says there is none (its Pause is the one by the
 * Train button).
 * @param {Object} s - the state of the panel.
 */
function paintRun(s) {
  const { ctx, run } = s;
  const found = shownRun(s);
  offerFailure(s);
  paintWorking(s, found);
  if (!fine(s) && found === null) {
    run.replaceChildren();
    return;
  }
  const family = found ? ctx.families.find((item) => item.id === found.family) : s.picker.family();
  const title = el("h2", { text: t(learnWords(family).title) });
  if (found) {
    const card = found.model ? ctx.info().models.find((item) => item.number === found.model) ?? null : null;
    const reason = runReason(found);  // the same sentence as the Runs list
    run.replaceChildren(title, ...(reason ? [el("p", { class: "muted", role: "status", text: reason })] : []), drawRunDetail(found, { family, now: Date.now(), view: s.view, onOpenModel: ctx.openVersion, hasModel: () => found.model_exists !== false, card, dataHref: reserveHref() }));
  } else if (s.queued) {
    run.replaceChildren(title, el("p", { class: "muted", role: "status", text: t("ui.models.train.queued") }));
  } else {
    run.replaceChildren(title, ...emptyRun(s));
  }
}

/**
 * Show on the card of a learning by example (anomaly, memory) the newest run when it failed: it has no run card
 * of its own, so without this Train would only offer to learn again with no word of the failure.
 * @param {Object} s - the state of the panel.
 */
function offerFailure(s) {
  if (fine(s)) {
    return;
  }
  const newest = s.feed.runs().find((item) => item.state !== "queued");
  if (newest?.state !== "failed" || newest.job === s.failedShown) {
    return;
  }
  s.failedShown = newest.job;
  s.learn.showFailure(runReason(newest), newest.error ?? "");
}

/**
 * Pause a running training (it keeps the epochs it finished, Resume goes on); the run read again says Stopping
 * (`cancel_requested`) until it ends. A training started elsewhere (the terminal, another tab) is followed from
 * here on, so its end gets the toast one started here gets.
 * @param {Object} s - the state of the panel.
 * @param {string} job - the job id of the run.
 */
async function cancel(s, job) {
  try {
    await cancelJob(job);
  } catch (cause) {
    /* the job may have ended in the meantime: the feed shows how */
  }
  if (!s.queued) {
    follow(s, { id: job });
  }
  await s.feed.refresh();
}

/**
 * Ask a running fine-tuning to stop now and make a version from its best epoch so far (Pause makes none).
 * @param {Object} s - the state of the panel.
 * @param {string} job - the job id of the run.
 */
async function keepBest(s, job) {
  s.keptJob = job;
  s.workingKeep.disabled = true;
  s.workingKeep.textContent = t("ui.models.run.stopping");
  try {
    await keepBestEpoch(job);
  } catch (cause) {
    s.keptJob = null;  // the request failed: the button is offered again
  }
  await s.feed.refresh();
}

/**
 * Tell how a training that ended well went: a version made current earlier keeps the suggestions, and a run of
 * boxes that suggested none says so.
 * @param {Object} s - the state of the panel.
 * @param {Object} ended - the job that ended.
 */
function toastDone(s, ended) {
  const model = ended.result?.model ?? "";
  const pinned = s.ctx.info().current ?? null;  // a version made current earlier keeps the suggestions
  const levels = ended.result?.levels ?? null;  // boxes only: the boxes it suggested, by level
  const none = levels !== null && Object.values(levels).every((count) => count === 0);
  if (pinned !== null && pinned !== model) {
    showToast(t("ui.models.train.done_pinned", { model, current: pinned }), { kind: "ok" });
  } else if (none) {
    showToast(SHAPE_TYPES.has(s.project.type) ? t("ui.models.train.done_no_objects", { model }) : t("ui.models.train.done_no_boxes", { model }), { kind: "info" });
  } else {
    showToast(t("ui.models.train.done", { model }), { kind: "ok" });
  }
}

/**
 * Find the training to follow after one was cancelled: the next one that waits or runs, if there is one.
 * @param {Array<Object>} runs - the runs of the feed.
 * @param {string} ended - the job that was cancelled.
 * @returns {Object|null} the job to follow (`{id}`), or null.
 */
export function nextTraining(runs, ended) {
  const next = runs.find((run) => run.kind !== "memory" && run.job !== ended && ["queued", "running"].includes(run.state));
  return next ? { id: next.job } : null;
}

/**
 * The toast key of a training that was paused or taken out of the queue.
 *
 * @param {{started?: boolean, resumable?: boolean}} ended The job as it ended.
 * @returns {string} The paused text when it can go on, else what was lost.
 */
function trainEndKey(ended) {
  if (!ended.started) return "ui.models.train.removed";
  return ended.resumable ? "ui.models.train.paused" : "ui.models.train.cancelled";
}

/**
 * Follow the queued job until it ends, then tell what happened. When it was cancelled (from this card or from
 * Runs) and another training waits or runs, the card follows that one.
 * @param {Object} s - the state of the panel.
 * @param {Object} job - the job the API answered.
 * @returns {Promise<void>} resolves when the training ended or the page was left.
 */
async function follow(s, job) {
  Object.assign(s, { watched: job.id, queued: true, stopWatching: s.feed.watch() });
  paint(s);
  const ended = await pollJob(job.id, () => undefined, s.signal);
  s.stopWatching();
  s.queued = false;
  if (s.signal.aborted || ended === null) {
    return;
  }
  await s.feed.refresh();
  await readPaused(s);
  await s.ctx.reload();
  if (ended.state === "failed") {
    s.failure = codeText(ended.error_code ?? "unknown", ended.error_params ?? {});
  } else if (ended.state === "cancelled") {
    showToast(t(trainEndKey(ended)), { kind: "info" });
    const next = nextTraining(s.feed.runs(), job.id);
    if (next) {
      await follow(s, next);
      return;
    }
  } else if (ended.state === "done") {
    toastDone(s, ended);
  }
  paint(s);
}

/**
 * Start the training. When the pretrained weights of the variant are not downloaded yet, the consent
 * dialog is shown first and the request is sent only after the person agreed (the server's answer
 * `weights_consent_required` is still handled, for weights that went away meanwhile).
 * @param {Object} s - the state of the panel.
 * @param {boolean} agreed - the person already agreed to the download.
 * @returns {Promise<void>} resolves when the job ended or was refused.
 */
async function train(s, agreed) {
  const { picker, ctx } = s;
  s.failure = "";
  if (!picker.valid()) {
    return;
  }
  const choice = picker.choice();
  const weights = picker.family()?.variants.find((item) => item.id === choice.variant)?.weights ?? null;
  if (!agreed && weights && !weights.cached) {
    if (!(await askConsent(weights, learnWords(picker.family()).consent, weights.label || variantLabel(ctx.families, choice.family, choice.variant)))) {
      return;
    }
    agreed = true;
  }
  Object.assign(s, { queued: true, started: true });  // started here: the short start stays
  paint(s);
  try {
    const job = await api(`${s.base}/train`, { method: "POST", body: { family: choice.family, variant: choice.variant, device: s.device, params: choice.params, consent: agreed }, quiet: true });
    rememberRun(s);
    if (weights && agreed) {
      weights.cached = true;  // the download is queued with the job: the next run does not ask again
    }
    await follow(s, job);
  } catch (cause) {
    s.queued = false;
    if (cause instanceof ApiError && cause.code === "weights_consent_required") {
      paint(s);
      if (await askConsent(cause.params, learnWords(picker.family()).consent, cause.params?.label || variantLabel(ctx.families, choice.family, choice.variant))) {
        await train(s, true);
      }
      return;
    }
    s.failure = cause instanceof ApiError ? errorText(cause) : String(cause);
    paint(s);
  }
}
