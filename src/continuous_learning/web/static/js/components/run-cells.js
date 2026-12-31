/**
 * The cells of a run in Models > Runs: its name (its number, which never changes), the examples it learned from,
 * its reference measure (the primary number with its interval and n, or why there is none) and why it made no
 * version, in words.
 * @module components/run-cells
 */

import { codeText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { measureN, measureStatus } from "../shell/measure.js";

/**
 * Tell whether a run has a reference measure with a value (the column shows only while some run has one).
 * @param {Object} run - a run (`state`, `model`, `measure`).
 * @returns {boolean} true when the measure of its version was made.
 */
export function isMeasured(run) {
  return run.state === "done" && Boolean(run.model) && measureStatus(run.measure) === "measured" && Boolean(primaryOf(run.measure).estimate);
}

/**
 * Give the name of a run: its number, which never changes.
 * @param {Object} run - a run (`seq`).
 * @returns {string} for example "Run 14".
 */
export function runName(run) {
  if (run.state === "queued" && !run.seq) {
    return t("ui.models.runs.queued_name", { place: run.place ?? 1 });
  }
  return t("ui.models.runs.name", { number: run.seq ?? "–" });
}

/** The name of each main metric of a measure, by the `primary` the server writes in it. */
const PRIMARY_KEYS = { macro_f1: "ui.evaluate.macro", map50: "ui.evaluate.box.map", miou: "ui.evaluate.region.miou", auroc: "ui.models.compare.auroc" };

/**
 * Pick the primary number of a measure: the value its `primary` names (macro-F1, mAP50 of boxes or masks, mIoU or
 * the image AUROC); a run with no measure yet is named by what its family answers with. A multi-label measure gives
 * its micro-F1, as its version card does, as a plain value (`plain`): that measure has no intervals.
 * @param {Object|null} measure - the measure of the version of a run.
 * @param {Array<string>} [produces] - what the family of the run answers with (`region_probs`, `instance_masks`...).
 * @returns {{estimate: Object|null, n: number, key: string, plain: boolean}} the value with its interval (only
 *   `value` when `plain`), its n (images) and the key of its name.
 */
export function primaryOf(measure, produces = []) {
  if (measure?.multi_label) {
    const value = measure.micro_f1;
    return { estimate: typeof value === "number" ? { value } : null, n: measureN(measure), key: "ui.evaluate.multi.micro", plain: true };
  }
  const output = measure?.output ?? ["region_probs", "instance_masks"].find((name) => produces.includes(name));
  const guessed = output === "region_probs" ? "miou" : output === "instance_masks" || produces.includes("boxes") ? "map50" : produces.includes("anomaly_maps") ? "auroc" : "macro_f1";
  const primary = measure?.primary ?? guessed;
  const key = primary === "map50" && output === "instance_masks" ? "ui.evaluate.mask.map" : (PRIMARY_KEYS[primary] ?? "ui.evaluate.macro");
  return { estimate: measure?.[primary] ?? null, n: measureN(measure), key, plain: false };
}

/**
 * Pick the footnote that says what the measure column is: mIoU, mAP50, the image AUROC of the anomaly type, the
 * micro-F1 of several classes per image or macro-F1.
 * @param {Array<Object>} runs - the runs of the list.
 * @returns {string} the key of the text.
 */
export function measureNoteKey(runs) {
  if (runs.some((run) => run.measure?.multi_label)) {
    return "ui.models.runs.measure_note_multi";
  }
  const primaries = new Set(runs.map((run) => run.measure?.primary));
  if (primaries.has("miou")) {
    return "ui.models.runs.measure_note_miou";
  }
  if (primaries.has("map50")) {
    return "ui.models.runs.measure_note_map";
  }
  return primaries.has("auroc") ? "ui.models.runs.measure_note_auroc" : "ui.models.runs.measure_note";
}

/**
 * Make the cell of the reference measure: the value, or a muted dash that says why there is none in its tooltip.
 * @param {Object} run - a run.
 * @returns {HTMLElement} the `td`.
 */
export function measureTd(run) {
  const text = measureCell(run);
  if (text === t("ui.models.runs.not_measured")) {
    return el("td", { class: "num muted", title: t("ui.models.runs.not_measured_why"), text: "–" });
  }
  if (text === t("ui.models.runs.measure_gone")) {
    return el("td", { class: "num muted", title: t("ui.models.runs.measure_gone_why"), text: "–" });
  }
  return el("td", { class: "num", text });
}

/**
 * Write the reference measure of a run for a cell: value, 95% interval and n, or why there is none.
 * @param {Object} run - a run (`measure`, `state`).
 * @returns {string} "0.82 (0.74–0.89) · n 240", "Not enough data", "Not measured", "Version deleted" or "–" without
 *   a version.
 */
export function measureCell(run) {
  if (run.state !== "done" || !run.model) {
    return "–";
  }
  if (run.model_exists === false) {
    return t("ui.models.runs.measure_gone");  // the measure was kept in the card of the version, deleted since
  }
  const status = measureStatus(run.measure);
  if (status === "not_enough_data") {
    return t("ui.models.runs.not_enough");
  }
  const primary = primaryOf(run.measure);
  if (status !== "measured" || !primary.estimate) {
    return t("ui.models.runs.not_measured");
  }
  const { value, low, high } = primary.estimate;
  if (primary.plain) {
    return t("ui.models.runs.measure_cell_plain", { value: formatDecimal(value), n: formatNumber(primary.n) });
  }
  return t("ui.models.runs.measure_cell", { value: formatDecimal(value), low: formatDecimal(low), high: formatDecimal(high), n: formatNumber(primary.n) });
}

/**
 * Say why the measure tile of a running run has no value yet, and for the image AUROC what it is.
 * @param {Object} run - a run (`state`).
 * @param {{key: string}} primary - the primary number of its measure (`primaryOf`).
 * @returns {string} the sentence, or "" once the run is not running.
 */
export function pendingNote(run, primary) {
  if (run.state !== "running") {
    return "";
  }
  const gloss = primary.key === PRIMARY_KEYS.auroc ? ` ${t("ui.models.run.auroc_gloss")}` : "";
  return `${t("ui.models.run.measure_pending")}${gloss}`;
}

/**
 * Write what goes under the reference measure of a run in its card, where the value is the tile: the 95% interval
 * and n, or why there is no value.
 * @param {Object} run - a run (`measure`, `state`, `model`).
 * @returns {string} "95% interval 0.74–0.89 · n 240", the words of `measureCell` without a value, or "".
 */
export function measureNote(run) {
  const primary = primaryOf(run.measure);
  const text = measureCell(run);
  if (text === "–") {
    return "";
  }
  if (run.model_exists === false || measureStatus(run.measure) !== "measured" || !primary.estimate) {
    return text;
  }
  const { low, high } = primary.estimate;
  if (primary.plain) {
    return t("ui.models.runs.plain_note", { n: formatNumber(primary.n) });
  }
  return t("ui.models.runs.interval_note", { low: formatDecimal(low), high: formatDecimal(high), n: formatNumber(primary.n) });
}

/**
 * Write the examples a run learned from: images, and boxes for a type of boxes.
 * @param {Object} run - a run (`support`).
 * @returns {string} "320 images" or "320 images · 1,840 boxes", "–" when unknown.
 */
export function examplesCell(run) {
  const support = run.support ?? {};
  if (typeof support.images !== "number") {
    return "–";
  }
  if (typeof support.boxes === "number") {
    return t("ui.models.runs.images_boxes", { n: formatNumber(support.images), boxes: formatNumber(support.boxes) });
  }
  return t("ui.models.runs.images", { n: formatNumber(support.images) });
}

/**
 * Say why a run did not make a version, in words. A paused fine-tuning tells the epochs it kept: its checkpoint is
 * written at the end of each epoch, so Resume starts the epoch under way again.
 * @param {Object} run - a run (`state`, `error`, `kind`, `epochs`, `history`).
 * @returns {string} the sentence, or "" for a run that is running or done.
 */
export function runReason(run) {
  if (run.resumable) {
    const total = Number(run.epochs ?? 0);
    if (total <= 0) {
      return t("ui.models.runs.paused_note");
    }
    const done = Math.min((run.history ?? []).length, total);
    return t("ui.models.runs.paused_epochs_note", { done: formatNumber(done), total: formatNumber(total), next: formatNumber(Math.min(done + 1, total)) });
  }
  if (run.state === "cancelled") {
    return t("ui.models.runs.cancelled_note");
  }
  if (run.state !== "failed") {
    return "";
  }
  return run.error === "interrupted" ? t("ui.models.runs.interrupted") : t("ui.models.runs.failed", { reason: codeText(run.error ?? "unknown", run.error_params ?? {}) });
}
