/**
 * The card of one training: its state, the epoch it is on, the time it still needs, the live charts of the loss and
 * of the validation macro-F1, and what it used (parameters and the split of the examples). A running training has
 * a Cancel button; a cancelled one keeps what it finished. The numbers are the ones of the run log, so the card can
 * be drawn again at every poll.
 *
 * A detection training has no epochs to chart: its log names the step it is on (`step`: reading the images,
 * finding boxes, measuring, writing the version), and once its version exists the card says in one line what it
 * learned from and what it measured on the reference images.
 * @module components/run-detail
 */

import { el } from "../shell/dom.js";
import { FINETUNE, bestEpoch, localized, nameWithSize, secondsLeft } from "../shell/families.js";
import { formatDate, formatDecimal, formatDuration, formatNumber } from "../shell/format.js";
import { hasText, t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { isUnscored, measureStatus } from "../shell/measure.js";
import { ANOMALY, DETECTION, SEGMENTATION } from "../shell/types.js";
import { shownState, stateBadge } from "../shell/activity.js";
import { megabytesText, weightsLoaded } from "./learn-texts.js";
import { drawCurves, metricOf } from "./run-chart.js";

/** The steps of a detection training, in order (the `step` of its run log). */
const BOX_STEPS = ["reading", "finding", "measuring", "writing"];
/** The steps of a learning from examples, in order. */
const MEMORY_STEPS = ["reading", "learning", "measuring", "writing"];
/** The steps of a learning of the anomaly type: it scores the images nobody labeled before it measures. */
const ANOMALY_STEPS = ["reading", "learning", "scoring", "measuring", "writing"];
/** The phases of a job that read the examples and the images before any box or mask is found. */
const READING_PHASES = ["download", "load", "embed", "embeddings", "patches", "prompts", "support", "encode"];
/** The phase of the job that measures the images kept to measure: the step `measuring` before it only scores. */
const MEASURE_PHASE = "measure";
/** The icon of each state of a step. */
const STEP_MARK = { done: "check", current: "sparkle", pending: "status_none", stopped: "stop" };

/**
 * Write a value of a parameter as text.
 * @param {*} value - the value.
 * @returns {string} "yes" or "no" for a boolean, else the value.
 */
function paramText(value) {
  if (typeof value === "boolean") {
    return value ? t("ui.models.param.yes") : t("ui.models.param.no");
  }
  return String(value);
}

/**
 * Write a parameter as it was asked and, when the training used another value, that value next to it.
 * @param {*} value - the value asked.
 * @param {*} used - the value used (`params_used` of the run or of the card), or undefined.
 * @returns {string} for example "4", or "4 (2 used)" when a batch was halved.
 */
function usedText(value, used) {
  return used === undefined || used === value ? paramText(value) : t("ui.models.param.used", { value: paramText(value), used: paramText(used) });
}

/**
 * List the parameters a run used with the names of the form: the values asked, with the value the training used
 * instead where it changed one (a batch halved to fit, `params_used`).
 * @param {Object} run - the run or the version card (`params`, `params_used`).
 * @param {Object|undefined} family - its family (for the names).
 * @returns {Array<[string, string]>} name and value of each parameter.
 */
export function paramRows(run, family) {
  const props = family?.params?.properties ?? {};
  const used = run.params_used ?? {};
  return Object.entries(run.params ?? {}).map(([name, value]) => [localized(props[name]?.["x-label"]) || name, usedText(value, used[name])]);
}

/** The words of each warning a version keeps (`warned` of its card, `ml/versions/card_warnings.py`). */
const WARNING_TEXT = {
  batch_reduced: (params) => t("ui.models.warning.batch_reduced", { asked: formatNumber(params.asked ?? 0), count: Number(params.batch_size ?? 0) }),
  bad_image: (_, count) => t("ui.models.warning.bad_image", { count }),
  warm_start_skipped: (params) => t(params.reason === "classes" ? "ui.models.warning.warm_start_classes" : "ui.models.warning.warm_start_unreadable"),
  bank_sampled: (params) => t("ui.models.warning.bank_sampled", { kept: formatNumber(params.kept ?? 0), patches: formatNumber(params.patches ?? 0) }),
  epochs_extended: (params) => t("ui.models.warning.epochs_extended", { asked: Number(params.asked ?? 0), epochs: Number(params.epochs ?? 0), steps: formatNumber(params.steps ?? 0) }),
};

/**
 * Say in words the warnings a version kept while it learned; a code without words here is left out.
 * @param {Array<{code: string, params: Object, count: number}>|undefined} warned - `warned` of a card or of a run
 *   (empty for a version made before the warnings were kept).
 * @returns {Array<string>} one sentence per warning.
 */
export function warningTexts(warned) {
  return (warned ?? []).filter((item) => WARNING_TEXT[item.code]).map((item) => WARNING_TEXT[item.code](item.params ?? {}, item.count ?? 1));
}

/**
 * Say what the validation examples of a fine-tuning are, and that they are not the images kept to measure.
 * @param {{train?: number}|null|undefined} split - the split of the examples of the run or of its version.
 * @returns {Array<HTMLElement>} the line (none without a split).
 */
export function splitNote(split) {
  return split?.train === undefined ? [] : [el("p", { class: "muted run-split-note", text: t("ui.models.run.split_why") })];
}

/**
 * Say that the job of a run stopped and started again from the beginning, or that it went on from what it kept and
 * how much was already done: the epochs a training kept (it goes on from its last complete epoch; while it runs, its
 * log has them before its first batch tells), else what the step it runs kept. While it goes on, it also says that
 * it still makes one version; once it ended (paused again, cancelled, failed), only what happened, so a run that
 * went on from its checkpoint never reads as started again.
 * @param {{resumed?: number, state: string, kept_epochs?: number, epochs?: number, history?: Array<Object>,
 *   progress?: {done?: number, total?: number, kept?: number}}} run - the run of the API.
 * @returns {Array<HTMLElement>} the line (none when the job never went back to the queue).
 */
export function restartedNote(run) {
  if ((run.resumed ?? 0) === 0) {
    return [];
  }
  const goesOn = ["running", "queued"].includes(run.state);
  // once it ended, its history also holds the epochs made after it went on: only the log says what it kept
  const epochs = run.kept_epochs ?? (goesOn ? (run.history ?? []).length : 0);
  const [kept, total] = epochs > 0 ? [epochs, run.epochs ?? 0] : [run.progress?.kept ?? 0, run.progress?.total ?? 0];
  return [el("p", { class: "muted run-restarted", text: t(restartedKey(goesOn, kept > 0, epochs > 0), { done: formatNumber(kept), total: formatNumber(total) }) })];
}

/**
 * Choose the sentence of `restartedNote`; a run that ended promises no version.
 * @param {boolean} goesOn - true while the run is running or queued.
 * @param {boolean} kept - true when it went on from what an earlier attempt did.
 * @param {boolean} epochs - true when what it kept is counted in epochs.
 * @returns {string} the key of the sentence.
 */
function restartedKey(goesOn, kept, epochs) {
  if (!kept) {
    return goesOn ? "ui.models.run.restarted" : "ui.models.run.restarted_ended";
  }
  if (epochs) {
    return goesOn ? "ui.models.run.resumed_epochs" : "ui.models.run.resumed_epochs_ended";
  }
  return goesOn ? "ui.models.run.resumed" : "ui.models.run.resumed_ended";
}

/**
 * Make the notes of the warnings a version kept: one muted line each, like the other notes of a card.
 * @param {Array<Object>|undefined} warned - `warned` of a card or of a run.
 * @returns {Array<HTMLElement>} the lines (none without warnings).
 */
export function warningNotes(warned) {
  return warningTexts(warned).map((text) => el("p", { class: "muted run-warning", text }));
}

/**
 * Say how long a run that ended ran, as the Activity list does.
 * @param {{state: string, started?: string|null, finished?: string|null}} run - a run of the API.
 * @returns {string} for example "12 min", or "" while the run has not ended or its times are unknown.
 */
export function ranFor(run) {
  const seconds = (Date.parse(run.finished) - Date.parse(run.started)) / 1000;
  return run.state === "done" && seconds >= 0 ? formatDuration(seconds) : "";
}

/**
 * Give the "Duration" fact of a run that ended.
 * @param {Object} run - a run of the API.
 * @returns {Array<HTMLElement>} the term and its value, or none when `ranFor` has nothing to say.
 */
function durationFacts(run) {
  const ran = ranFor(run);
  return ran ? [el("dt", { text: t("ui.models.run.duration") }), el("dd", { text: ran })] : [];
}

/**
 * Say under the epochs why they are more than asked (a small project trains to a minimum of steps), or that a
 * running training may stop earlier.
 * @param {Object} run - a run (`state`, `params.epochs`).
 * @param {number} total - the epochs the training runs at most.
 * @returns {string} the note, or "" for a finished run that ran what was asked.
 */
export function epochNote(run, total) {
  const asked = Number(run.params?.epochs ?? 0);
  if (asked > 0 && total > asked) {
    return t("ui.models.run.extended", { asked });
  }
  return run.state === "running" ? t("ui.models.run.at_most") : "";
}

/**
 * Make one tile of numbers.
 * @param {string} label - what it is.
 * @param {string} value - the number or words.
 * @param {string} [note] - a muted line under it.
 * @param {string} [help] - a plain explanation of the label, shown as its tooltip.
 * @returns {HTMLElement} the tile.
 */
export function tile(label, value, note = "", help = "") {
  return el("div", { class: "metric" }, el("span", { class: "metric-label", text: label, title: help || null }), el("span", { class: "metric-value", text: value }), note ? el("span", { class: "metric-note muted", text: note }) : null);
}

/**
 * Tell whether a run goes by steps instead of epochs (a learning by example). A fine-tuning family never does: the core
 * writes the steps of every training of boxes or shapes (and calls each of them `kind: finetune`), yet a fine-tuning
 * has epochs, a loss and curves like the other types. A detection run of another family is one before its first step
 * too, so its card never shows the Epoch and Loss tiles.
 * @param {Object} run - a run of `GET .../runs`.
 * @param {Object|null} [family] - the family of the run.
 * @returns {boolean} false for a fine-tuning family; else true when its log has a `step`, or it is a detection run
 *   without epochs.
 */
export function isBoxRun(run, family = null) {
  if (family?.approach === FINETUNE) {
    return false;
  }
  return typeof run.step === "string" || (run.type === DETECTION && (run.history ?? []).length === 0);
}

/**
 * Name the family and the size of a run once (a size already in the name of the family is not repeated).
 * @param {Object} run - a run (`family`, `variant`).
 * @param {Object|undefined} family - its family.
 * @returns {string} for example "Fine-tuning DINOv2 ViT-B/14" or "Linear probe · ViT-S/14".
 */
export function runTitle(run, family) {
  return nameWithSize(localized(family?.name) || run.family, family?.variants.find((item) => item.id === run.variant)?.label ?? run.variant ?? "");
}

/**
 * Say how far a running learning by example is: the images done of all, in the phase it names, and the time left.
 * @param {Object} run - a run with the `progress` and `eta_seconds` of its job.
 * @returns {string} for example "Suggesting for the images: 2 of 31 images · up to about 30 min left", the MB of the
 *   weights while they download, "Loading the model" once they are in, or "".
 */
export function boxProgress(run) {
  const progress = run.progress;
  if (run.state !== "running" || !progress || !(progress.total > 0)) {
    return "";
  }
  if (weightsLoaded(progress)) {
    return t("ui.learn.phase.loading");
  }
  const bytes = progress.unit === "bytes";
  const countKey = progress.unit === "batches" ? "ui.models.boxrun.batches" : "ui.models.boxrun.count";
  const count = bytes ? megabytesText(progress) : t(countKey, { done: progress.done, total: progress.total });
  const phaseKey = `ui.activity.phase.${progress.phase}`;
  const phase = bytes ? t("ui.activity.phase.download") : progress.phase && hasText(phaseKey) ? t(phaseKey) : "";
  const left = typeof run.eta_seconds === "number" ? t("ui.models.run.left", { time: formatDuration(run.eta_seconds) }) : "";
  return [phase ? `${phase}: ${count}` : count, left].filter(Boolean).join(" · ");
}

/**
 * Say the step a run by example is at (it has no epoch, so the line by the Train button follows its steps).
 * @param {Object} run - a running run of `GET .../runs` with a `step`.
 * @returns {string} for example "Working: Finding boxes. The steps are in the card below."
 */
export function stepStatus(run) {
  const step = runStep(run);
  const name = run.type === SEGMENTATION && step === "finding" ? "finding_masks" : step;
  return t("ui.models.run.working_step", { step: t(`ui.models.boxrun.step.${name}`) });
}

/**
 * Write the line that says what a version of polygons and masks learned from and what it measured (mask mAP50 for
 * separate objects, mIoU for the class of each pixel).
 * @param {Object} card - the version card (`number`, `counts`, `support`, `measure`, `output`).
 * @param {string} name - the name of its family.
 * @returns {{learned: string, measured: string, reserve: boolean}} the two sentences, and whether to offer to
 *   reserve reference images (nothing was measured).
 */
function maskRunLine(card, name) {
  const learned = t("ui.models.maskrun.learned", { model: card.number, family: name, objects: formatNumber(card.counts?.instances ?? 0), images: formatNumber(card.support?.n ?? 0) });
  const measure = card.measure ?? {};
  const status = measureStatus(measure);
  const regions = card.output === "region_probs";
  if (status === "measured") {
    const found = regions ? measure.miou : measure.map50;
    return { learned, measured: t(regions ? "ui.models.maskrun.measured_regions" : "ui.models.maskrun.measured_masks", { images: formatNumber(measure.n.images), value: formatDecimal(found.value), low: formatDecimal(found.low), high: formatDecimal(found.high) }), reserve: false };
  }
  if (status === "not_enough_data") {
    return { learned, measured: t(regions ? "ui.models.maskrun.not_enough_regions" : "ui.models.maskrun.not_enough_masks", { floor: measure.floor }), reserve: true };
  }
  if (isUnscored(measure)) {
    return { learned, measured: t("ui.models.maskrun.unscored"), reserve: false };
  }
  return { learned, measured: t("ui.models.boxrun.no_reference"), reserve: true };
}

/**
 * Give the step a run is at, as the job reports it: a learning by examples writes "finding" in its log as its worker
 * starts, then first reads the examples and the images (the phases of `READING_PHASES`), which is still reading.
 * @param {{step?: string, progress?: {phase?: string|null}}} run - the run.
 * @returns {string} the step.
 */
function runStep(run) {
  if (run.type === ANOMALY && run.step === "measuring" && run.progress?.phase !== MEASURE_PHASE) {
    return "scoring";  // the job writes "measuring" before it reads and scores the images; its phase says what it does
  }
  return run.step === "finding" && READING_PHASES.includes(run.progress?.phase) ? "reading" : run.step;
}

/**
 * Give the state of each step of a detection training.
 * @param {Object} run - the run (`state`, `step`).
 * @returns {Array<{step: string, state: string}>} one entry per step (`ANOMALY_STEPS` for the anomaly type,
 *   `MEMORY_STEPS` for a learning from examples, else `BOX_STEPS`), its state `done`, `current`,
 *   `pending` or `stopped`: every step is done once the run is done; a cancelled or failed run stopped at its step.
 */
export function boxSteps(run) {
  const steps = run.type === ANOMALY ? ANOMALY_STEPS : run.kind === "memory" ? MEMORY_STEPS : BOX_STEPS;
  const at = Math.max(0, steps.indexOf(runStep(run)));
  return steps.map((step, index) => {
    if (run.state === "done" || index < at) {
      return { step, state: "done" };
    }
    if (index > at) {
      return { step, state: "pending" };
    }
    return { step, state: run.state === "running" ? "current" : "stopped" };
  });
}

/**
 * Write the line that says what a version of boxes learned from and what it measured.
 * @param {Object} card - the version card (`number`, `counts`, `support`, `measure`).
 * @param {string} name - the name of its family.
 * @returns {{learned: string, measured: string, reserve: boolean}} the two sentences, and whether to offer to
 *   reserve reference images (nothing was measured).
 */
export function boxRunLine(card, name) {
  if (card.type === SEGMENTATION) {
    return maskRunLine(card, name);
  }
  const learned = t("ui.models.boxrun.learned", { model: card.number, family: name, boxes: formatNumber(card.counts?.instances ?? 0), images: formatNumber(card.support?.n ?? 0) });
  const measure = card.measure ?? {};
  const status = measureStatus(measure);
  if (status === "measured") {
    return { learned, measured: t("ui.models.boxrun.measured", { images: formatNumber(measure.n.images), value: formatDecimal(measure.map50.value), low: formatDecimal(measure.map50.low), high: formatDecimal(measure.map50.high) }), reserve: false };
  }
  if (status === "not_enough_data") {
    return { learned, measured: t("ui.models.boxrun.not_enough", { floor: measure.floor }), reserve: true };
  }
  return { learned, measured: t("ui.models.boxrun.no_reference"), reserve: true };
}

/**
 * Draw the card of a detection training: its steps and, once its version exists, the line of what it learned and
 * measured.
 * @param {Object} run - a run of `GET .../runs` with a `step`.
 * @param {Object} options - as `drawRunDetail`, with `card` (the version it made, or null) and `dataHref` (where
 *   reference images are reserved, or null).
 * @returns {HTMLElement} the card.
 */
function drawBoxRun(run, { family, onOpenModel = null, hasModel = () => true, card = null, dataHref = null }) {
  const name = runTitle(run, family);
  const head = el("div", { class: "run-head" }, el("div", { class: "run-title" }, el("h2", { text: name }), stateBadge(shownState(run))));
  const steps = el("ol", { class: "box-steps", "aria-label": t("ui.models.boxrun.steps") }, ...boxSteps(run).map((item) => el("li", { class: `box-step box-step-${item.state}`, "aria-current": item.state === "current" ? "step" : null }, icon(STEP_MARK[item.state]), el("span", { text: t(`ui.models.boxrun.step.${run.type === SEGMENTATION && item.step === "finding" ? "finding_masks" : item.step}`) }), item.state === "current" || item.state === "stopped" ? el("span", { class: "sr-only", text: t(`ui.models.boxrun.state.${item.state}`) }) : null)));
  const progress = boxProgress(run);
  const counted = progress ? el("p", { class: "muted box-run-progress", role: "status", text: progress }) : null;
  let line = null;
  if (card) {
    const said = boxRunLine(card, localized(family?.name) || run.family);
    line = el("p", { class: "box-run-line" }, el("span", { text: said.learned }), " ", el("span", { text: said.measured }), said.reserve && dataHref ? el("a", { class: "btn-link box-run-reserve", href: dataHref, text: t("ui.models.boxrun.reserve") }) : null);
  }
  const facts = el("dl", { class: "facts" }, el("dt", { text: t("ui.models.run.started") }), el("dd", { text: formatDate(run.started) }), ...durationFacts(run), ...(run.model ? [el("dt", { text: t("ui.models.run.version") }), el("dd", {}, onOpenModel && hasModel(run.model) ? el("button", { type: "button", class: "btn btn-link", text: t("ui.models.run.open_version", { model: run.model }), onclick: () => onOpenModel(run.model) }) : el("span", { text: hasModel(run.model) ? `m${run.model}` : t("ui.models.run.version_deleted", { model: run.model }) }))] : []));
  const rows = paramRows(run, family);
  const params = rows.length > 0 ? el("details", { class: "run-params" }, el("summary", { text: t("ui.models.run.params") }), el("dl", { class: "facts" }, ...rows.flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: value })]))) : null;
  return el("section", { class: "run-card", "aria-label": name }, head, ...restartedNote(run), steps, counted, line, ...warningNotes(run.warned), facts, params);
}

/**
 * Draw the card of a run.
 * @param {Object} run - a run of `GET .../runs`.
 * @param {Object} options - how to draw it.
 * @param {Object|undefined} options.family - the family of the run (names of the parameters and of the family).
 * @param {number} options.now - the time now in milliseconds (the time left is counted from it).
 * @param {{open: boolean}} options.view - whether the table of the numbers is shown (kept across redraws).
 * @param {Function|null} [options.onOpenModel] - called with the version number when "Open the version" is pressed.
 * @param {Function} [options.hasModel] - tells whether a version still exists (a deleted one is named, not linked).
 * @param {Object|null} [options.card] - the card of the version the run made (a detection run says what it measured).
 * @param {string|null} [options.dataHref] - where reference images are reserved (a detection run without a measure).
 * @returns {HTMLElement} the card.
 */
export function drawRunDetail(run, options) {
  if (isBoxRun(run, options.family)) {
    return drawBoxRun(run, options);
  }
  const { family, now, view, onOpenModel = null, hasModel = () => true } = options;
  const history = run.history ?? [];
  const total = Number(run.epochs ?? run.params?.epochs ?? 0);
  const metric = metricOf(history, run.type, family);
  const best = bestEpoch(history, metric.key);
  const last = history[history.length - 1];
  const left = run.state === "running" ? secondsLeft(run, now) : null;
  const bestRow = history.find((row) => row.epoch === best);
  const name = runTitle(run, family);
  const status = run.state === "running" ? (history.length === 0 ? t("ui.models.run.preparing") : left === null ? t("ui.models.run.finishing") : t("ui.models.run.left", { time: formatDuration(left) })) : "";
  const head = el("div", { class: "run-head" }, el("div", { class: "run-title" }, el("h2", { text: name }), stateBadge(shownState(run)), status ? el("span", { class: "muted", text: status }) : null));
  const split = run.split ?? {};
  const tiles = el("div", { class: "metrics" }, tile(t("ui.models.run.epoch"), total > 0 ? t("ui.models.run.epoch_of", { done: history.length, total }) : String(history.length), epochNote(run, total)), tile(t("ui.models.chart.loss"), last ? formatDecimal(last.loss) : "–"), tile(t(metric.best), bestRow ? formatDecimal(bestRow[metric.key]) : "–", bestRow ? t("ui.models.run.at_epoch", { epoch: best }) : ""), tile(t("ui.models.run.examples"), split.train !== undefined ? String(split.train + split.validation) : "–", split.train !== undefined ? t("ui.models.run.split", { train: split.train, validation: split.validation }) : ""));
  const rows = paramRows(run, family);
  const facts = el("dl", { class: "facts" }, el("dt", { text: t("ui.models.run.started") }), el("dd", { text: formatDate(run.started) }), ...durationFacts(run), ...(run.model ? [el("dt", { text: t("ui.models.run.version") }), el("dd", {}, onOpenModel && hasModel(run.model) ? el("button", { type: "button", class: "btn btn-link", text: t("ui.models.run.open_version", { model: run.model }), onclick: () => onOpenModel(run.model) }) : el("span", { text: hasModel(run.model) ? `m${run.model}` : t("ui.models.run.version_deleted", { model: run.model }) }))] : []));
  const params = rows.length > 0 ? el("details", { class: "run-params" }, el("summary", { text: t("ui.models.run.params") }), el("dl", { class: "facts" }, ...rows.flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: value })]))) : null;
  return el("section", { class: "run-card", "aria-label": name }, head, ...restartedNote(run), tiles, ...splitNote(run.split), drawCurves(run, best, view), ...warningNotes(run.warned), facts, params);
}
