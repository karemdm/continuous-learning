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
import { el } from "../shell/dom.js";
import { BOXES_UNIT, OBJECTS_UNIT, deviceKind, deviceOptions, licenceName, runsAsTraining, variantLabel, writeChoice } from "../shell/families.js";
import { formatDuration, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { requestFilter } from "../shell/image-filter.js";
import { pollJob } from "../shell/poll.js";
import { estimateSeconds, pastRate } from "../shell/train-estimate.js";
import { modelsHref, parseHash, readQuery } from "../shell/routes.js";
import { showToast } from "../shell/toast.js";
import { SHAPE_TYPES, typePath } from "../shell/types.js";
import { createAutoLearnRow } from "./auto-learn-row.js";
import { createGoalLine } from "./goal-status.js";
import { createLikelyNote, latestChoice } from "./likely-choice.js";
import { classSwatch } from "./class-chip.js";
import { askConsent, createLearnPanel } from "./learn-panel.js";
import { createModelPicker, radioMove } from "./model-picker.js";
import { createPopover } from "./popover.js";
import { reserveHref, reserveLink } from "./reserve-link.js";
import { drawRunDetail, stepStatus } from "./run-detail.js";
import { readTrainChoice, saveTrainChoice } from "./train-choice.js";


const MEMORY_FIELDS = ["head", "no_orientation", "symmetries"];
const MAX_CHIPS = 12;  // more classes than this: the first 12 and "+N" with the rest in a popover

/** The texts of the side column for each unit of the examples: a title, the empty sentence, the count and the button. */
const EXAMPLE_WORDS = { title: "ui.models.train.examples", none: "ui.models.train.no_examples", count: "ui.models.train.example_count", start: "ui.models.train.start" };
const BOX_WORDS = { title: "ui.models.train.boxes", none: "ui.models.train.no_boxes", none_open: "ui.models.train.no_boxes_complete", count: "ui.models.train.box_count", start: "ui.models.train.start_boxes" };
const OBJECT_WORDS = { title: "ui.models.train.objects", none: "ui.models.train.no_objects", none_open: "ui.models.train.no_objects_complete", count: "ui.models.train.object_count", start: "ui.models.train.start_objects" };

/**
 * Make one chip of a class: the swatch, the name and the count (muted).
 * @param {{id: string, name: string, color: string}} item - the class.
 * @param {number} count - its examples.
 * @returns {HTMLElement} the list item.
 */
function classChip(item, count) {
  return el("li", { class: "class-chip" }, classSwatch(item), el("span", { class: "class-chip-name", text: item.name }), el("span", { class: "muted", text: formatNumber(count) }));
}

/**
 * Make the "+N" of a long list: a button that opens a popover with the classes that did not fit (Esc closes it and
 * gives the focus back to the button).
 * @param {HTMLElement[]} rest - the chips that did not fit.
 * @returns {HTMLElement} the list item.
 */
function moreChips(rest) {
  const panelId = `chips-more-${Math.random().toString(36).slice(2, 8)}`;
  const label = t("ui.models.train.more_classes", { count: rest.length });
  const button = el("button", { type: "button", class: "chips-more-button", "aria-haspopup": "dialog", "aria-controls": panelId, "aria-label": label, text: `+${rest.length}` });
  const panel = el("div", { class: "chips-more-pop", id: panelId, role: "dialog", "aria-label": label, tabindex: "-1", hidden: true }, el("ul", { class: "class-chips" }, ...rest));
  const wrapper = el("li", { class: "chips-more" }, button, panel);
  createPopover({ wrapper, button, panel });
  button.addEventListener("click", () => {
    if (!panel.hidden) {
      panel.focus();
    }
  });
  return wrapper;
}

/**
 * Make the list of the examples per class, each with its swatch and name, the class with most examples first (equal
 * counts keep the order of the classes); past 12 classes it shows the first 12 and "+N".
 * @param {Array<{id: string, name: string, color: string}>} classes - the classes of the type.
 * @param {Object<string, number>} perClass - examples by class id.
 * @returns {HTMLElement} the list.
 */
export function examplesList(classes, perClass) {
  const counted = classes.filter((item) => (perClass[item.id] ?? 0) > 0);
  const items = counted.sort((a, b) => perClass[b.id] - perClass[a.id]).map((item) => classChip(item, perClass[item.id]));
  const shown = items.length > MAX_CHIPS ? [...items.slice(0, MAX_CHIPS), moreChips(items.slice(MAX_CHIPS))] : items;
  return el("ul", { class: "class-chips" }, ...shown);
}

/**
 * Keep the choice of the picker in the address without a new history entry (Back does not walk through clicks); the
 * address changes only while the Train tab is open, and only its own keys.
 * @param {string} projectId - the project.
 * @param {{group: string|null, network: string|null, size: string|null}} choice - the choice.
 */
function placeChoice(projectId, choice) {
  const query = readQuery(window.location.hash);
  const tab = parseHash(window.location.hash).tab;
  if (query.run || (tab && tab !== "train")) {
    return;
  }
  window.history.replaceState(window.history.state, "", modelsHref(projectId, "train", writeChoice(choice)));
}

/**
 * Give the choice the picker starts with: the one of the address, else the family and the size last chosen here for
 * the type (the Learn button of Data and Label uses them).
 * @param {{id: string, type: string}} project - the project and the type worked on.
 * @returns {Object<string, string>} the query the picker reads.
 */
function startQuery(project) {
  const query = readQuery(window.location.hash);
  const kept = query.network ? null : readTrainChoice(project.id, project.type);
  return kept ? { ...query, network: kept.family, size: kept.variant ?? "" } : query;
}

/**
 * Draw the panel again after the choice changed, keep it for the Learn button of Data and Label when the family
 * learns with that button and, for the anomaly type, read the learn state for the family chosen (the Normal images
 * it needs depend on it).
 * @param {Object} s - the state of the panel (`asked`: the family the learn state was last read for).
 */
function followChoice(s) {
  paint(s);
  if (!runsAsTraining(s.picker.family())) {
    saveTrainChoice(s.project.id, s.project.type, s.picker.choice());
  }
  const id = s.picker.family()?.id ?? null;
  if (s.project.type === "anomaly" && s.learn && id !== s.asked) {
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
 * @param {Object|null} ctx.reference - the reference summary of the labels (`total`, `per_class`).
 * @param {number} ctx.inProgress - the images In progress (boxes, not complete): detection training leaves them out.
 * @param {AbortSignal} ctx.signal - aborted when the page is left.
 * @param {Object} ctx.feed - the runs feed.
 * @param {Function} ctx.reload - read the versions and the runs again.
 * @param {Function} ctx.openRuns - go to the Runs tab.
 * @returns {{element: HTMLElement, repaint: Function, adopt: Function}} the panel, a function that reads the examples
 *   again and draws it, and `adopt(job)`: follow a training job that was started before (the page was reloaded, or the
 *   person left Models and came back) so the card, the button and the versions behave as if it started here.
 */
export function createTrainPanel(ctx) {
  const s = createState(ctx);
  s.picker = createModelPicker({ type: s.project.type, families: ctx.families, state: ctx.info().state, kind: deviceKind(s.device, s.auto), onChange: () => followChoice(s), onInstalled: ctx.restart, signal: ctx.signal, query: startQuery(s.project), onPlace: (choice) => placeChoice(s.project.id, choice) });
  s.learn = createLearnPanel({
    projectId: s.project.id,
    type: s.project.type,
    signal: s.signal,
    onLearned: () => ctx.reload(),
    onOpenVersion: (number) => ctx.openVersion(number),
    getBlock: () => (s.picker.family() === null ? t("ui.models.picker.none_usable") : ""),
    primary: true,
    compact: true,
    autoLearn: true,
    getOptions: () => learnOptions(s),
  });
  buildElements(s);
  s.deviceBar.addEventListener("keydown", (event) => onDeviceKey(s, event));
  s.feed.subscribe(() => paintRun(s));
  paint(s);
  return {
    element: s.element,
    repaint: () => repaint(s),
    adopt: (job) => (s.watched === null ? follow(s, job) : Promise.resolve()),
  };
}

/**
 * Make the state of the panel.
 * @param {Object} ctx - what the page knows.
 * @returns {Object} the state: `watched` is the job id of the training started here (its card stays after it ended).
 */
function createState(ctx) {
  const { project, base, signal, feed, devices } = ctx;
  return { ctx, project, base, signal, feed, devices, auto: devices.auto, usable: devices.ml_python.ok, device: "auto", watched: null, stopWatching: null, stopping: false, failure: "", queued: false, view: { open: false }, asked: null, learn: null };
}

/**
 * Give the fields of a learning of a memory family from the choice of the picker.
 * @param {Object} s - the state of the panel.
 * @returns {Object} the body fields of `POST .../learn`.
 */
function learnOptions(s) {
  const choice = s.picker.choice();
  const values = Object.fromEntries(Object.entries({ ...choice.defaults, ...choice.params }).filter(([name]) => MEMORY_FIELDS.includes(name)));
  return { family: choice.family ?? undefined, variant: choice.variant, device: s.device, params: s.project.type === "anomaly" ? choice.params : undefined, head: values.head ?? "auto", no_orientation: values.no_orientation ?? false, symmetries: values.symmetries ?? 4 };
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
  s.goal = createGoalLine(project, { className: "train-goal" });  // a quiet note, never a block on Start
  s.goal.refresh();
  s.likely = createLikelyNote(project.id, project.type);  // the Likely level chosen in Evaluate for the next round
  s.consent = el("p", { class: "muted side-note" });
  s.start = el("button", { type: "button", class: "btn btn-primary", id: "train-start", onclick: () => train(s, false) }, icon("sparkle"), el("span"));
  s.error = el("p", { class: "field-error", role: "alert" });
  s.workingText = el("p", { class: "muted", role: "status" });
  s.workingCancel = el("button", { type: "button", class: "btn btn-secondary", onclick: () => s.workingJob && cancel(s, s.workingJob) });
  s.working = el("div", { class: "train-working", hidden: true }, s.workingText, s.workingCancel);
  s.problem = el("div", { class: "notice notice-warn", hidden: true }, el("p", { role: "alert" }));
  s.examplesTitle = el("h3", { class: "side-label", text: t("ui.models.train.examples") });
  // a type of boxes trains in a job: its "Learn again on its own" row lives here, outside the card of the memory families
  s.boxAuto = createAutoLearnRow({ base: typePath(project.id, project.type), signal: s.signal, onSaved: () => ctx.reload(), onOpenVersions: (number) => ctx.openVersion(number), onLearnOnce: () => train(s, false), images: true });
  s.deviceBar = el("div", { class: "segmented", role: "radiogroup", "aria-labelledby": "train-device-label" });
  s.deviceWhy = el("div", { class: "sr-only" });
  s.deviceHelp = el("p", { class: "muted field-help", id: "train-device-help", text: t("ui.models.train.device_help") });
  s.pace = el("p", { class: "muted field-help", id: "train-pace", hidden: true });
  const device = el("div", { class: "field" }, el("span", { class: "field-label", id: "train-device-label", text: t("ui.models.train.device") }), s.deviceBar, s.deviceWhy, s.deviceHelp, s.pace);
  const side = el("aside", { class: "train-side", "aria-labelledby": "train-side-title" }, el("h2", { id: "train-side-title", text: t("ui.models.train.this_run") }), s.problem, s.examplesTitle, s.examples, s.reference, s.leftOut, s.likely.element, s.goal.element, device, s.consent, s.memoryHost, s.boxAuto.element, el("div", { class: "side-actions" }, s.working, s.start, s.learn.button, s.error));
  s.run = el("section", { class: "train-run", "aria-live": "polite" });
  s.element = el("div", { class: "train" }, el("div", { class: "train-layout" }, s.picker.element, side), s.run);
}

/**
 * Read the examples again and draw the panel.
 * @param {Object} s - the state of the panel.
 */
function repaint(s) {
  s.learn.refresh();
  paint(s);
}

/**
 * Move between the devices with the arrow keys.
 * @param {Object} s - the state of the panel.
 * @param {KeyboardEvent} event - the key.
 */
function onDeviceKey(s, event) {
  const buttons = [...s.deviceBar.querySelectorAll("button:not([aria-disabled='true'])")];
  const target = radioMove(buttons.length, buttons.indexOf(document.activeElement), event.key);
  if (target !== null && buttons.length > 0) {
    event.preventDefault();
    buttons[target].click();
    s.deviceBar.querySelector('[aria-checked="true"]')?.focus();
  }
}

/**
 * Choose the device the run asks for (Automatic, CPU or GPU) and move the defaults of the picker to its kind.
 * @param {Object} s - the state of the panel.
 * @param {string} value - "auto" or a device id.
 */
function chooseDevice(s, value) {
  s.device = value;
  s.picker.setDevice(deviceKind(s.device, s.auto));
  paint(s);
}

/**
 * Build the button of one device.
 * @param {Object} s - the state of the panel.
 * @param {{key: string, value: string, reason: string|null}} item - the device and why it cannot be used (or null).
 * @returns {HTMLElement} the radio button.
 */
function deviceButton(s, item) {
  const on = item.value === s.device && item.reason === null;
  return el("button", { type: "button", role: "radio", "data-device": item.key, "aria-checked": String(on), "aria-disabled": item.reason ? "true" : null, "aria-describedby": item.reason ? `train-device-${item.key}-why` : null, tabindex: on ? "0" : "-1", title: item.reason ? t(item.reason) : "", text: t(`ui.models.device.${item.key}`), onclick: () => (on || item.reason ? undefined : chooseDevice(s, item.value)) });
}

/**
 * Draw the three choices again for the family chosen: the ones it cannot use stay in the group with
 * `aria-disabled`, the reason in a tooltip and in a description the screen reader reads.
 * @param {Object} s - the state of the panel.
 */
function drawDevice(s) {
  const options = deviceOptions(s.devices.devices, s.picker.family());
  const current = options.find((item) => item.value === s.device && item.reason === null);
  if (!current) {
    s.device = "auto";
  }
  s.deviceWhy.replaceChildren(...options.filter((item) => item.reason).map((item) => el("span", { id: `train-device-${item.key}-why`, text: t(item.reason) })));
  s.deviceBar.replaceChildren(...options.map((item) => deviceButton(s, item)));
  const kind = deviceKind(s.device, s.auto);
  s.picker.setDevice(kind);
  s.deviceHelp.textContent = t(s.device === "auto" ? "ui.models.train.device_help" : kind === "cpu" ? "ui.models.train.device_help_cpu" : "ui.models.train.device_help_gpu");
}

/**
 * Say when a training is long on the device chosen (a family marked slow for that kind of device) and how long it may take, from
 * the earlier trainings of this project with the same family, variant and kind of device.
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
  const slow = fine(s) && family?.devices?.[kind] === "slow";
  const parts = [slow ? t(kind === "cpu" ? "ui.models.train.slow_cpu" : "ui.models.train.slow_device") : "", seconds !== null ? t("ui.models.train.estimate", { duration: formatDuration(seconds) }) : slow ? t("ui.models.train.estimate_later") : ""];
  pace.textContent = parts.filter(Boolean).join(" ");
  pace.hidden = pace.textContent === "";
  pace.className = slow ? "notice-inline field-help" : "muted field-help";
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
 * Draw the examples the run learns from, the line of the reference and the images left out.
 * @param {Object} s - the state of the panel.
 * @param {Object} state - the learn state of the type.
 * @param {Object} words - the text keys of the unit (examples, boxes or objects).
 * @param {boolean} boxes - the examples are objects drawn on images.
 * @param {number} total - the examples.
 */
function paintExamples(s, state, words, boxes, total) {
  const { examples, ctx } = s;
  s.examplesTitle.textContent = t(words.title);
  examples.replaceChildren(total > 0 ? examplesList(s.project.classes, state.per_class) : el("p", { class: "muted", text: noExamples(s, words) }));
  examples.prepend(el("p", { class: "side-count", text: t(words.count, { count: total, shown: formatNumber(total), images: formatNumber(state.support) }) }));
  if (fine(s) && state.latest !== null) {
    const again = boxes ? t("ui.models.train.again_images", { count: state.new_since_last, model: state.latest }) : t("ui.learn.again.text", { count: state.new_since_last, model: state.latest });
    examples.children[0].after(el("p", { class: "muted", text: state.new_since_last > 0 ? again : t(boxes ? "ui.models.train.again_none_images" : "ui.learn.again.none", { model: state.latest }) }));
  }
  const ref = ctx.reference;
  s.reference.replaceChildren(...(ref && ref.total > 0 ? [t("ui.models.train.reference", { count: ref.total, shown: formatNumber(ref.total) })] : [t("ui.models.train.no_reference"), " ", reserveLink()]));
  s.leftOut.hidden = !(ctx.inProgress > 0);
  s.leftOut.replaceChildren(t("ui.models.train.in_progress", { count: ctx.inProgress, shown: formatNumber(ctx.inProgress) }), " ", el("button", { type: "button", class: "btn btn-link btn-sm", text: t("ui.models.train.in_progress_show"), onclick: () => showInProgress(s) }));
}

/**
 * Draw the side column and the run card.
 * @param {Object} s - the state of the panel.
 */
function paint(s) {
  const { learn, start, devices, memoryHost } = s;
  drawDevice(s);
  const { state } = s.ctx.info();
  const family = s.picker.family();
  const total = Object.values(state.per_class).reduce((sum, count) => sum + count, 0);
  const shapes = state.unit === OBJECTS_UNIT;
  const boxes = state.unit === BOXES_UNIT || shapes;  // the examples are objects drawn on images
  const words = shapes ? OBJECT_WORDS : boxes ? BOX_WORDS : EXAMPLE_WORDS;
  paintExamples(s, state, words, boxes, total);
  const chosen = boxes ? null : latestChoice(s.ctx.info().models);
  s.likely.show(chosen?.model ?? null, chosen?.choice);
  s.problem.hidden = s.usable;
  if (!s.usable) {
    s.problem.firstElementChild.textContent = codeText(devices.ml_python.error_code ?? "ml_python_unavailable", devices.ml_python.error_params ?? {});
  }
  s.consent.textContent = family && family.variants.length > 0 && family.licence?.weights !== "none" ? t("ui.models.train.consent", { licence: licenceName(family.licence?.weights), code: licenceName(family.licence?.code) }) : "";
  const blocked = !s.usable || family === null || s.queued || s.feed.runs().some((item) => item.state === "running");
  memoryHost.hidden = fine(s);
  // a training run has its own "Learn again on its own" row: the card of the memory families (with its own row) stays out of the page
  if (fine(s) === memoryHost.contains(learn.card)) {
    memoryHost.replaceChildren(...(fine(s) ? [] : [learn.card]));
  }
  start.hidden = !fine(s);
  learn.button.hidden = fine(s);
  start.disabled = blocked || total === 0;  // nothing to learn from: no weights question, the card says why
  start.title = total === 0 ? noExamples(s, words) : "";
  start.querySelector("span").textContent = t(words.start, { count: total, shown: formatNumber(total) });
  drawPace(s, boxes ? state.support : total);
  s.boxAuto.update(boxes && fine(s) ? state.auto ?? null : null);
  s.boxAuto.refreshTexts();
  learn.refreshTexts();
  s.error.textContent = s.failure;
  paintRun(s);
}

/**
 * Say that no run goes on, with a link to every run.
 * @param {Object} s - the state of the panel.
 * @returns {HTMLElement[]} the sentence and the link.
 */
function emptyRun(s) {
  const runs = s.feed.runs();
  const others = runs.filter((item) => item.family !== s.picker.family()?.id).length;
  const text = others > 0 && others === runs.length ? t("ui.models.train.run_empty_others", { count: others, n: others }) : t("ui.models.train.run_empty");
  return [el("p", { class: "muted", text }), el("button", { type: "button", class: "btn btn-link", text: t("ui.models.train.all_runs"), onclick: () => s.ctx.openRuns() })];
}

/**
 * Say, next to the Train button, that a training goes on, how far it is and offer Cancel there (the card with the
 * curves is further down the page); while it waits in the queue, offer Remove from queue.
 * @param {Object} s - the state of the panel.
 * @param {Object|null} found - the run on show.
 */
function paintWorking(s, found) {
  const running = found !== null && found.state === "running";
  s.working.hidden = !(running || (s.queued && found === null));
  s.workingJob = running ? found.job : s.watched;
  s.workingCancel.hidden = s.workingJob === null;
  s.workingCancel.disabled = s.stopping;
  if (!running) {
    s.workingText.textContent = t("ui.models.train.queued");
    s.workingCancel.textContent = t(s.stopping ? "ui.models.run.removing" : "ui.models.run.remove_queue");
    return;
  }
  const history = found.history ?? [];
  const total = Number(found.epochs ?? found.params?.epochs ?? 0);
  const noEpoch = typeof found.step === "string" && history.length === 0;
  s.workingText.textContent = noEpoch ? stepStatus(found) : history.length === 0 ? t("ui.models.run.preparing") : t("ui.models.train.working", { done: history.length, total: total > 0 ? total : history.length });
  s.workingCancel.disabled = s.stopping;
  s.workingCancel.textContent = t(s.stopping ? "ui.models.run.stopping" : "ui.models.run.cancel");
}

/**
 * Draw the card of the run that goes on (or the sentence that says there is none).
 * @param {Object} s - the state of the panel.
 */
function paintRun(s) {
  const { ctx, run } = s;
  const found = shownRun(s);
  paintWorking(s, found);
  if (!fine(s) && found === null) {
    run.replaceChildren();
    return;
  }
  const title = el("h2", { text: t("ui.models.train.run_title") });
  if (found) {
    const family = ctx.families.find((item) => item.id === found.family);
    const card = found.model ? ctx.info().models.find((item) => item.number === found.model) ?? null : null;
    const reason = found.state === "cancelled" ? t("ui.models.runs.cancelled_note") : "";  // the same sentence as the Runs list
    run.replaceChildren(title, ...(reason ? [el("p", { class: "muted", role: "status", text: reason })] : []), drawRunDetail(found, { family, now: Date.now(), view: s.view, stopping: s.stopping, onCancel: () => cancel(s, found.job), onOpenModel: ctx.openVersion, hasModel: () => found.model_exists !== false, card, dataHref: reserveHref() }));
  } else if (s.queued) {
    run.replaceChildren(title, el("p", { class: "muted", role: "status", text: t("ui.models.train.queued") }));
  } else {
    run.replaceChildren(title, ...emptyRun(s));
  }
}

/**
 * Ask a running training to stop (it keeps the epochs it finished).
 * @param {Object} s - the state of the panel.
 * @param {string} job - the job id of the run.
 */
async function cancel(s, job) {
  s.stopping = true;
  paintRun(s);
  try {
    await api(`/api/jobs/${job}/cancel`, { method: "POST", quiet: true });
  } catch (cause) {
    /* the job may have ended in the meantime: the feed shows how */
  }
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
 * Follow the queued job until it ends, then tell what happened. When it was cancelled (from this card or from
 * Runs) and another training waits or runs, the card follows that one.
 * @param {Object} s - the state of the panel.
 * @param {Object} job - the job the API answered.
 * @returns {Promise<void>} resolves when the training ended or the page was left.
 */
async function follow(s, job) {
  Object.assign(s, { watched: job.id, queued: true, stopping: false, stopWatching: s.feed.watch() });
  paint(s);
  const ended = await pollJob(job.id, () => undefined, s.signal);
  s.stopWatching();
  s.queued = false;
  if (s.signal.aborted || ended === null) {
    return;
  }
  await s.feed.refresh();
  await s.ctx.reload();
  if (ended.state === "failed") {
    s.failure = codeText(ended.error_code ?? "unknown", ended.error_params ?? {});
  } else if (ended.state === "cancelled") {
    showToast(t(ended.started ? "ui.models.train.cancelled" : "ui.models.train.removed"), { kind: "info" });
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
    if (!(await askConsent(weights, "ui.models.train.consent_accept", variantLabel(ctx.families, choice.family, choice.variant)))) {
      return;
    }
    agreed = true;
  }
  s.queued = true;
  paint(s);
  try {
    const job = await api(`${s.base}/train`, { method: "POST", body: { family: choice.family, variant: choice.variant, device: s.device, params: choice.params, consent: agreed }, quiet: true });
    if (weights && agreed) {
      weights.cached = true;  // the download is queued with the job: the next run does not ask again
    }
    await follow(s, job);
  } catch (cause) {
    s.queued = false;
    if (cause instanceof ApiError && cause.code === "weights_consent_required") {
      paint(s);
      if (await askConsent(cause.params, "ui.models.train.consent_accept", variantLabel(ctx.families, choice.family, choice.variant))) {
        await train(s, true);
      }
      return;
    }
    s.failure = cause instanceof ApiError ? errorText(cause) : String(cause);
    paint(s);
  }
}
