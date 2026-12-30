/**
 * The words of learning a type: the name of the way a version learned, the result line with its measure, what
 * learning again does, the label of the button and the title of the step that runs.
 * @module components/learn-texts
 */

import { shortClassNames } from "../shell/families.js";
import { formatDecimal, formatDuration, formatList, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { jobName, jobStep } from "../shell/job-names.js";
import { plainScore } from "./evaluate-multi.js";
import { MIN_NORMAL_IMAGES, similarText } from "../shell/measure.js";
import { ANOMALY } from "../shell/types.js";

export const EMBED = "ml_embed";
// what the learning still misses, by the reason of the learn state (the anomaly type: Normal images)
const REASON_KEYS = {
  need_normal: "ui.learn.reason.need_normal",
  need_normal_for_suggestions: "ui.learn.reason.need_normal_for_suggestions",
};
const NAMES = { prototype: "ui.learn.head.prototype", ridge: "ui.learn.head.ridge", knn: "ui.learn.head.knn", finetune: "ui.learn.head.finetune", bank: "ui.learn.head.bank", sigmoid: "ui.learn.head.sigmoid", "ano-padim": "ui.learn.head.padim", "ano-efficientad": "ui.learn.head.efficientad", "ano-winclip": "ui.learn.head.winclip", "ano-musc": "ui.learn.head.musc", "ano-dinomaly": "ui.learn.head.dinomaly", "ano-embedding": "ui.learn.head.embedding" };

/**
 * Name the way a version learned: its head, fine-tuning, or the bank of Normal patches of the anomaly type (a card
 * without a head).
 * @param {Object} card - a model card.
 * @returns {string} a key of `NAMES`.
 */
function headKind(card) {
  if (card.approach === "finetune") {
    return "finetune";
  }
  return card.head?.head ?? card.head?.kind ?? (card.family in NAMES ? card.family : "bank");
}

/**
 * Name, in plain words, the way a version learned (its head, fine-tuning, or the bank of Normal patches): the version
 * cards and the run cards show the same words as the sentence of the result.
 * @param {Object} card - a model card.
 * @returns {string} for example "boundary between the classes (ridge)".
 */
export function headName(card) {
  return t(NAMES[headKind(card)] ?? "ui.learn.head.prototype");
}

/** The sentence of each single-number measure, by its key in the card's `measure`. */
const MEASURED_TEXTS = {
  auroc: "ui.learn.result.measured_auroc",
  map50: "ui.learn.result.measured_mask_map",
  miou: "ui.learn.result.measured_miou",
};

/**
 * Word the measure of a card: image AUROC (anomaly), mask mAP50 (instances), mIoU (regions), or accuracy and
 * macro-F1 (classification). Instance cards count their images in `n.images`.
 * @param {Object} measure - the `measure` of a model card whose status is "measured".
 * @returns {string} the sentence that follows the start of the result line.
 */
function measuredText(measure) {
  const n = typeof measure.n === "object" ? measure.n.images : measure.n;
  const part = (key) => ({ value: formatDecimal(measure[key].value), low: formatDecimal(measure[key].low), high: formatDecimal(measure[key].high) });
  for (const [key, text] of Object.entries(MEASURED_TEXTS)) {
    if (measure[key]) {
      const one = part(key);
      return t(text, { n, [key]: one.value, low: one.low, high: one.high });
    }
  }
  if (measure.multi_label) {
    return t("ui.learn.result.measured_multi", { n, micro: plainScore(measure.micro_f1), f1: plainScore(measure.macro_f1) });
  }
  if (!measure.accuracy || !measure.macro_f1) {
    return t("ui.learn.result.none");
  }
  const accuracy = part("accuracy");
  const f1 = part("macro_f1");
  return t("ui.learn.result.measured", { n, accuracy: accuracy.value, low: accuracy.low, high: accuracy.high, f1: f1.value, f1_low: f1.low, f1_high: f1.high });
}

/**
 * Say in plain words, before the numbers, how a version did: how many images kept to measure it got right (a
 * classification with one class per image), and that it made no suggestion when no image was left to label.
 * @param {Object} card - a model card (`measure`, `suggested`).
 * @returns {string} for example "It got 127 of 130 images kept to measure right. ", or "".
 */
function plainStart(card) {
  const measure = card.measure ?? {};
  const right = measure.status === "measured" && measure.accuracy && typeof measure.n === "number"
    ? t("ui.learn.result.plain_right", { right: formatNumber(Math.round(measure.accuracy.value * measure.n)), n: measure.n, shown: formatNumber(measure.n) })
    : "";
  const none = card.suggested?.n === 0 ? t("ui.learn.result.no_suggestion") : "";
  return [right, none].filter(Boolean).map((text) => `${text} `).join("");
}

/**
 * Write the sentence that tells what a model measured, always with the number of images behind it, after a plain
 * summary (`plainStart`).
 * @param {Object} card - a model card (`number`, `support`, `head`, `measure`).
 * @param {boolean} [folded] - the line sits under a line that already names the version, so it does not name it again.
 * @returns {string} for example "Version m3: learned from 60 examples (k-NN: the most similar examples); measured on
 *   1,284 images kept to measure:
 *   accuracy 0.93 (0.92–0.95), macro-F1 0.91 (0.89–0.93)." (without "Version m3: " when folded).
 */
export function resultLine(card, folded = false) {
  const measure = card.measure ?? { status: "none", n: 0 };
  const head = { model: card.number, examples: card.support.n, head: headName(card) };
  const start = `${plainStart(card)}${t(folded ? "ui.learn.result.start_folded" : "ui.learn.result.start", head)}`;
  const similar = similarText(measure);
  const after = similar ? ` ${similar}` : "";
  if (measure.status === "measured") {
    return `${start}${measuredText(measure)}${after}`;
  }
  if (measure.status === "not_enough_data") {
    return `${start}${t("ui.learn.result.not_enough", { n: measure.n, floor: measure.floor })}${after}`;
  }
  return `${start}${t("ui.learn.result.none")}`;
}

/**
 * Write what a version learned from, short (Models).
 * @param {Object} card - a model card (`number`, `support`, `head`).
 * @returns {string} for example "m2 learned from 8 examples (k-NN: the most similar examples)."
 */
export function learnedText(card) {
  const head = headName(card);
  return t("ui.learn.summary.learned", { model: card.number, examples: card.support?.n ?? 0, head });
}

/**
 * Write what learning again means: how many examples are new, which version it creates and what it does to the
 * suggestions (labels are never touched).
 * @param {number} newest - the number of the newest version.
 * @param {number} fresh - examples more than the newest version learned from.
 * @param {number|null} current - the current version, or null while none was chosen.
 * @param {number|null} suggesting - the version the suggestions on the images come from, or null for none.
 * @returns {string} for example "5 new examples since m1. Learning again creates m2 and replaces the suggestions
 *   of the images nobody labeled; your labels are never changed."
 */
export function againText(newest, fresh, current, suggesting) {
  const count = fresh > 0 ? t("ui.learn.again.text", { count: fresh, model: newest }) : t("ui.learn.again.none", { model: newest });
  return `${count} ${againEffect(newest, current, suggesting)}`;
}

/**
 * Write what learning again does to the suggestions: while no version was made current the next version replaces the ones there are;
 * once one is current (the newest included) they stay from it until the next version is made current (labels are
 * never touched).
 * @param {number} newest - the number of the newest version.
 * @param {number|null} current - the current version, or null while none was chosen.
 * @param {number|null} suggesting - the version the suggestions on the images come from, or null for none (nothing
 *   to replace).
 * @returns {string} for example "Learning again creates m2 and replaces the suggestions of the images nobody labeled.
 *   Your labels are never changed."
 */
export function againEffect(newest, current, suggesting) {
  const next = newest + 1;
  if (current !== null) {
    return t("ui.learn.again.keeps", { next, current });
  }
  return t(suggesting === null ? "ui.learn.again.creates" : "ui.learn.again.replaces", { next });
}

/**
 * Word the button of a learning once a version exists: "Learn again", with how many examples came since when any did.
 * @param {number} fresh - examples (images, for a type of objects) more than the newest version learned from.
 * @returns {string} "Learn again" or "Learn again · 3 new".
 */
export function againLabel(fresh) {
  return fresh > 0 ? t("ui.learn.button_again_new", { count: fresh, shown: formatNumber(fresh) }) : t("ui.learn.button_again");
}

/**
 * Write the label of the button, which says what it learns from: the examples (the Normal images for the anomaly
 * type) before the first version; once a version exists the button says how many examples came since, when any
 * did ("Learn again · 3 new").
 * @param {Object} s - the state of the panel.
 * @param {Object|null} newest - the newest model card, or null before the first learning.
 * @param {Object|undefined} state - the learn state of the type, when it is read (`new_since_last`, `per_class`, `support`).
 * @returns {string} the text of the button.
 */
export function learnLabel(s, newest, state) {
  if (newest) {
    const fresh = state?.new_since_last ?? 0;
    if (fresh > 0) {
      return againLabel(fresh);
    }
    const prompts = s.type === ANOMALY && state && state.min_classes === 0 && (s.normalId === null || !state.per_class[s.normalId]);
    return t(prompts ? "ui.learn.button_again_prompts" : "ui.learn.button_again");
  }
  if (s.type === ANOMALY && state) {
    const count = s.normalId === null ? 0 : (state.per_class[s.normalId] ?? 0);
    if (count === 0 && state.min_classes === 0) {  // a family that works from sentences: no count to show
      return t("ui.learn.button_prompts");
    }
  }
  return examplesLabel(s.type, state?.per_class ?? {}, s.normalId, state?.support ?? 0);
}

/**
 * Name a first learning by what it learns from: the labeled examples, or for an anomaly type the images of its
 * reserved Normal class (no count gives the plain words).
 * @param {string} type - the annotation type.
 * @param {Object<string, number>} perClass - the labeled images per class id.
 * @param {string|null} normalId - the reserved Normal class of an anomaly type, or null.
 * @param {number} labeled - the labeled images: an image of several classes is one example.
 * @returns {string} the label of the button.
 */
export function examplesLabel(type, perClass, normalId, labeled) {
  if (type === ANOMALY) {
    const count = normalId === null ? 0 : (perClass[normalId] ?? 0);
    return t("ui.learn.button_normal", { count, shown: formatNumber(count) });
  }
  return t("ui.learn.button", { count: labeled, shown: formatNumber(labeled) });
}

/**
 * Tell whether a job has its model weights on disk and is loading the model (its progress still counts the bytes of
 * the download until the next step reports).
 * @param {{done?: number, total?: number, unit?: string}|undefined} progress - the progress of the job.
 * @returns {boolean} true when every byte of the weights is in.
 */
export function weightsLoaded(progress) {
  return progress?.unit === "bytes" && (progress.total ?? 0) > 0 && progress.done >= progress.total;
}

/**
 * Say how much of the model weights is downloaded, in MB.
 * @param {{done: number, total: number}} progress - the progress of the job, in bytes.
 * @returns {string} for example "45 of 156 MB".
 */
export function megabytesText(progress) {
  const megabytes = (bytes) => formatNumber(Math.round(bytes / 1e6));
  return t("ui.learn.download.megabytes", { done: megabytes(progress.done), total: megabytes(progress.total) });
}

/** The titles of a running job that work on the images: they name the job and its step as Activity does. */
const WORKING_KEYS = ["ui.learn.phase.embed", "ui.learn.phase.learn", "ui.learn.phase.suggest"];

/**
 * Give the title of the step of a job: a queued one says how many jobs run before it; a running one that works on the
 * images is named as Activity names it, with the step it is in ("Learning by examples · Reading the training
 * examples"), so each step's count reads as that step's and never as the learning starting again.
 * @param {Object} job - the job of the step (`ahead` comes with a queued job read by its id).
 * @returns {string} the title.
 */
export function phaseText(job) {
  if (job.state !== "running" && (job.ahead ?? 0) > 0) {
    return t("ui.learn.phase.queued_ahead", { count: formatNumber(job.ahead) });
  }
  const key = phaseKey(job);
  if (!WORKING_KEYS.includes(key) || !job.kind) {
    return t(key);
  }
  const step = jobStep(job);
  return step ? `${jobName(job)} · ${step}` : jobName(job);
}

/**
 * Give the key of the title of the step that runs.
 * @param {Object} job - the job of the step.
 * @returns {string} the text key.
 */
export function phaseKey(job) {
  if (job.state !== "running") {
    return "ui.learn.phase.queued";
  }
  const phase = job.progress?.phase;
  if (job.progress?.unit === "bytes" || phase === "download") {
    return weightsLoaded(job.progress) ? "ui.learn.phase.loading" : "ui.learn.phase.download";
  }
  if (phase === "load") {
    return "ui.learn.phase.loading";
  }
  if (job.kind === EMBED) {
    return "ui.learn.phase.embed";
  }
  // a job that names its step says it; an older one is told from its numbers
  const suggesting = phase ? phase === "suggest" : (job.progress?.total ?? 0) > 0;
  return suggesting ? "ui.learn.phase.suggest" : "ui.learn.phase.learn";
}

/**
 * Tell whether the type only waits for its first Normal images: a family that learns from fewer Normal images than
 * the suggestions need.
 * @param {Object} state - the learn state of the type (`reason`, `min_classes`).
 * @returns {boolean} true while that is all it misses.
 */
export function needsFirstNormal(state) {
  return state.reason === "need_normal" && state.min_classes < MIN_NORMAL_IMAGES;
}

/**
 * Say what the type still misses to learn, in its own words (the anomaly type: Normal images to learn, or to suggest).
 * A family that learns from fewer Normal images than the suggestions need names no minimum of its own: the sentence
 * names the Normal images the suggestions need, the one number of the goal line, and says that learning before them
 * makes no suggestion.
 * @param {Object} state - the learn state of the type (`reason`, `needed`, `min_classes`).
 * @returns {string} the sentence, or "" when the reason has no words of its own.
 */
export function missingText(state) {
  const suggest = formatNumber(MIN_NORMAL_IMAGES);
  if (needsFirstNormal(state)) {
    return t("ui.learn.reason.need_normal_first", { suggest });
  }
  const key = REASON_KEYS[state.reason];
  return key ? t(key, { n: formatNumber(state.needed), count: state.needed, shown: formatNumber(state.needed), minimum: formatNumber(state.min_classes), suggest }) : "";
}

/**
 * Say why a type cannot learn yet for want of examples: how many each class needs and which classes are short.
 * @param {Object} state - the learn state of the type (`per_class`, `class_names`, `min_per_class`, `min_classes`).
 * @param {boolean} [named] - name the short classes; false where a line nearby already names them (the goal line of
 *   Label), so the sentence stays short and whole.
 * @returns {string} the sentence; without a short class (the project has too few classes) it asks for another class, or for the classes when there is none.
 */
export function shortText(state, named = true) {
  const per = state.min_per_class ?? 1;
  const names = shortClassNames(state, per);
  const params = { minimum: state.min_classes ?? 2, per_class: per, names: formatList(names) };
  const none = Object.keys(state.per_class ?? {}).length === 0;
  if (names.length > 0) {
    return t(named ? "ui.learn.reason.few" : "ui.learn.reason.few_unnamed", params);
  }
  return t(none ? "ui.learn.reason.no_classes" : "ui.learn.reason.few_classes", params);
}

/**
 * Write the progress of a learning that counts training steps, with the time left once the pace is known: the
 * steps done since `first` was seen, over the seconds since then.
 * @param {{done: number, total: number}} progress - the progress of the job.
 * @param {{at: number, done: number}} first - when the steps were first seen in this page, and how many were done.
 * @param {number} now - the current time in milliseconds.
 * @returns {string} for example "Step 31 of 2,000 · about 3 h left".
 */
export function stepsText(progress, first, now) {
  const done = formatNumber(progress.done);
  const total = formatNumber(progress.total);
  const moved = progress.done - first.done;
  const seconds = (now - first.at) / 1000;
  if (moved <= 0 || seconds < 5) {
    return t("ui.learn.progress_steps", { done, total });
  }
  const left = ((progress.total - progress.done) * seconds) / moved;
  return t("ui.learn.progress_steps_left", { done, total, left: formatDuration(left) });
}
