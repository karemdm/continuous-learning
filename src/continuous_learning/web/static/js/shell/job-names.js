/**
 * The words of a job as the person knows it, the same on every screen (Activity, the learn panel of Data and Label,
 * Overview, Models): its name, from the action the person started, and the step it is in.
 * @module shell/job-names
 */

import { formatDecimal, formatDuration, formatNumber } from "./format.js";
import { hasText, t } from "./i18n.js";

/**
 * Give the kind of a job as the person started it. A job that is a step of a bigger action (learning first reads the
 * images in a job of its own, a suggestion may too) carries that action in `step_of`: its row is named and opens the
 * page as the action.
 * @param {{kind: string, params?: Object}} job - the job of the API.
 * @returns {string} the kind.
 */
export function kindOf(job) {
  return job.params?.step_of ?? job.kind;
}

/**
 * Tell an import that only put labels on images the project already had: nothing was added, some images were
 * duplicates and some labels were set, so "0 added, 40 duplicates" would read as an import that did nothing.
 * @param {{added?: number, duplicates?: number}|undefined} counts - the `counts` of the result of an import.
 * @param {{set?: number}|null|undefined} labels - the `labels` of the result, null for an import with no labels.
 * @returns {boolean} true when the import only labeled images already in the project.
 */
export function labelsOnKnownImages(counts, labels) {
  return (counts?.added ?? 0) === 0 && (counts?.duplicates ?? 0) > 0 && (labels?.set ?? 0) > 0;
}

/**
 * Write the score from which an accept job takes every suggestion, with the decimal mark of the language and the
 * decimals it was sent with (two at least).
 * @param {string} raw - the `min_score` of the params of the job ("0.9").
 * @returns {string} for example "0,90" in pt.
 */
function scoreText(raw) {
  const digits = Math.max(2, (raw.split(".")[1] ?? "").length);
  return formatDecimal(Number(raw), digits);
}

/**
 * Give the values the name of a job is worded with: the component a job installs or removes, as Settings >
 * Components names it, the two versions a comparison weighs and the score an accept job starts from.
 * @param {{params?: Object}} job - the job of the API.
 * @returns {{name: string, a?: number, b?: number, score?: string}} the name of the component (its id when it has
 *   no text), for the `{name}` of the kind, the versions of a comparison for `m{b}` and `m{a}`, and the score of an
 *   accept "above" a score.
 */
function nameParams(job) {
  const extra = String(job.params?.extra ?? "");
  const key = `ui.components.name.${extra}`;
  const minScore = job.params?.min_score;
  const score = minScore === undefined || minScore === null ? undefined : scoreText(String(minScore));
  return { name: hasText(key) ? t(key) : extra, a: job.params?.a, b: job.params?.b, model: job.params?.model, score };
}

/**
 * Give the name of the job as the person knows it: in the present while it waits or runs, in the past once it is
 * done, and as a plain noun ("Model training") once it failed or was cancelled, so it claims neither that it is going
 * on nor that it happened. An accept from a score (`min_score`) is named by that score, not as the Likely ones: it
 * takes the Uncertain suggestions too.
 * @param {{kind: string, state?: string, params?: Object}} job - the job of the API.
 * @returns {string} the translated kind ("Installing SAM 2.1" names the component), or the kind itself when it has no
 *   text.
 */
export function jobName(job) {
  const above = job.params?.min_score !== undefined && job.params?.min_score !== null && hasText(`ui.activity.kind.${kindOf(job)}.above`);
  const labelsOnly = job.kind === "import_images" && job.state === "done" && labelsOnKnownImages(job.result?.counts, job.result?.labels);
  const kind = above ? `${kindOf(job)}.above` : labelsOnly ? "import_images.labels" : kindOf(job);
  const suffix = { done: ".ended", failed: ".stopped", cancelled: ".stopped" }[job.state] ?? "";
  const kindKey = `ui.activity.kind.${kind}${hasText(`ui.activity.kind.${kind}${suffix}`) ? suffix : ""}`;
  const kindText = t(kindKey, nameParams(job));
  return kindText === kindKey ? kind : kindText;
}

/**
 * Say the step the job is in, as a secondary detail of its row.
 * @param {{kind: string, params?: Object, progress?: {phase?: string|null}}} job - the job of the API.
 * @returns {string} the step ("Downloading the model weights"; a job that is a step of a bigger action says what it
 *   does, "Embedding the images", before it names a phase), or "" when the job names none, the text is unknown or it
 *   only repeats the name.
 */
export function jobStep(job) {
  const phase = job.progress?.phase;
  if (!["queued", "running"].includes(job.state)) {
    return "";
  }
  const phaseKey = phase ? `ui.activity.phase.${phase}` : `ui.activity.kind.${job.kind}`;
  const phaseText = phase || job.params?.step_of ? t(phaseKey, { found: formatNumber(job.progress?.done ?? 0) }) : phaseKey;
  return phaseText === phaseKey || phaseText === jobName(job) ? "" : phaseText;
}

/**
 * Say where a running job is: its step, the count of that step and the time left, as Activity and the learn panel
 * say them.
 * @param {{state: string, progress?: {done?: number, total?: number, unit?: string, phase?: string|null},
 *   eta_seconds?: number|null}} job - the job of the API.
 * @returns {string} for example "Reading the training examples · 9 of 31 · up to about 19 min left", or "" for a job
 *   that waits.
 */
export function jobProgress(job) {
  if (job.state !== "running") {
    return "";
  }
  const { done = 0, total = 0, unit } = job.progress ?? {};
  const count = total > 0 && unit !== "bytes" ? t("ui.learn.progress", { done: formatNumber(done), total: formatNumber(total) }) : "";
  const left = typeof job.eta_seconds === "number" ? t("ui.models.run.left", { time: formatDuration(job.eta_seconds) }) : "";
  return [jobStep(job), count, left].filter(Boolean).join(" · ");
}
