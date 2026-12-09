/**
 * "Learn and suggest": the button, the progress card and the result line of learning a project type from its
 * examples, shared by the Label screen and the Data page.
 *
 * The button is disabled, with the reason written beside it, until at least two classes have two examples. A click
 * asks the API to learn (`POST .../learn`); when the images still have to be read by the model the first answer is
 * the embedding job and the first time the person is asked, in a dialog, whether the weights may be downloaded
 * (size, licence and where they are kept). The card then follows the embedding job and the learning job that it
 * queues (`next_job`), with the same polling the imports use, and ends with one line: the model, how many examples
 * it learned from and what it measured on the reference images, always with n. Once a model exists the button reads
 * "Learn again (m2)" and a line says how many examples are new, what the button creates and what happens to the
 * suggestions. A job that is already waiting or running when the panel is drawn (the page was reloaded, or
 * the person came back from another screen) is followed again; the state of the type is read as soon as the panel is created, so the button is right on opening: the card, the progress and Cancel show it and the button
 * stays disabled; the server also answers a second click with that same job. Nothing here writes a label: the suggestions arrive in the label files and the screens
 * read them.
 * @module components/learn-panel
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { createAutoLearnBar } from "./auto-learn-bar.js";
import { createAutoLearnRow } from "./auto-learn-row.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { learnsKind, variantLabel } from "../shell/families.js";
import { findActiveJob, pollJob } from "../shell/poll.js";
import { writeSetting } from "../shell/store.js";
import { showToast } from "../shell/toast.js";
import { typePath } from "../shell/types.js";

const EMBED = "ml_embed";
const LEARN = "learn_and_suggest";
/** The area of the texts of the consent dialog for each thing that can be downloaded. */
const CONSENT_AREA = { weights: "learn", example: "example" };
const AUTO_POLL = 3000;  // ms between two reads of the state while a learning that started on its own runs
const NAMES = { prototype: "ui.learn.head.prototype", ridge: "ui.learn.head.ridge", knn: "ui.learn.head.knn", finetune: "ui.learn.head.finetune", bank: "ui.learn.head.bank", "ano-padim": "ui.learn.head.padim", "ano-efficientad": "ui.learn.head.efficientad", "ano-winclip": "ui.learn.head.winclip", "ano-musc": "ui.learn.head.musc", "ano-dinomaly": "ui.learn.head.dinomaly" };
// what the learning still misses, by the reason of the learn state (the anomaly type: Normal images)
const REASON_KEYS = {
  need_normal: "ui.learn.reason.need_normal",
  need_normal_for_suggestions: "ui.learn.reason.need_normal_for_suggestions",
};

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
  return card.head?.head ?? (card.family in NAMES ? card.family : "bank");
}

/**
 * Say which family the state of an anomaly type is asked for: the one chosen, since a family that works from
 * sentences needs no Normal image.
 * @param {string} type - the annotation type.
 * @param {Object} options - what `getOptions()` gives (`family`).
 * @returns {string} the query string (empty for another type or when no family is chosen yet).
 */
function modelsQuery(type, options) {
  const chosen = type === "anomaly" ? options.family : undefined;
  return chosen ? `?family=${encodeURIComponent(chosen)}` : "";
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
  if (!measure.accuracy || !measure.macro_f1) {
    return t("ui.learn.result.none");
  }
  const accuracy = part("accuracy");
  const f1 = part("macro_f1");
  return t("ui.learn.result.measured", { n, accuracy: accuracy.value, low: accuracy.low, high: accuracy.high, f1: f1.value, f1_low: f1.low, f1_high: f1.high });
}

/**
 * Write the sentence that tells what a model measured, always with the number of images behind it.
 * @param {Object} card - a model card (`number`, `support`, `head`, `measure`).
 * @returns {string} for example "Model m3: learned from 60 examples (k-NN); measured on 1,284 reference images:
 *   accuracy 0.93 (0.92–0.95), macro-F1 0.91 (0.89–0.93)."
 */
export function resultLine(card) {
  const measure = card.measure ?? { status: "none", n: 0 };
  const head = { model: card.number, examples: card.support.n, head: t(NAMES[headKind(card)] ?? "ui.learn.head.prototype") };
  const start = t("ui.learn.result.start", head);
  if (measure.status === "measured") {
    return `${start}${measuredText(measure)}`;
  }
  if (measure.status === "not_enough_data") {
    return `${start}${t("ui.learn.result.not_enough", { n: measure.n, floor: measure.floor })}`;
  }
  return `${start}${t("ui.learn.result.none")}`;
}

/**
 * Ask whether something may be downloaded (the weights of a model the first time it reads the images, or an example
 * project). The same dialog serves both; the texts come from `what`.
 * @param {Object} params - `{licence}` and, for the weights, `{component, variant}` of the `weights_consent_required`
 *   error or, for an example, `{source}` of the `example_consent_required` error.
 * @param {string} [accept] - the text key of the button that agrees ("Download and learn" by default).
 * @param {string} [name] - the name of what is downloaded as the person knows it (the family size label, the name of
 *   the example); the internal component and variant are written when it is empty.
 * @param {string} [what] - what is downloaded, `weights` or `example`: it picks the texts (`ui.<area>.consent.title`,
 *   `body`, `licence`, `where`, `private` and, when `params.source` is given, `source`).
 * @returns {Promise<boolean>} true when the person agreed.
 */
export function askConsent(params, accept = "ui.learn.consent.accept", name = "", what = "weights") {
  return new Promise((resolve) => {
    let answered = false;
    const text = (part, values = {}) => t(`ui.${CONSENT_AREA[what]}.consent.${part}`, values);
    const facts = [el("li", { text: text("licence", { licence: params.licence }) })];
    if (params.source) {
      facts.push(el("li", { text: text("source", { source: params.source }) }));
    }
    facts.push(el("li", { text: text("where") }), el("li", { text: text("private") }));
    openDialog({
      title: text("title"),
      body: el(
        "div",
        { class: "form" },
        el("p", { text: text("body", { name: name || `${params.component} ${params.variant}` }) }),
        el("ul", { class: "learn-consent-facts" }, ...facts),
      ),
      actions: [
        {
          label: t(accept),
          kind: "primary",
          onClick: () => {
            answered = true;
            resolve(true);
          },
        },
      ],
      onClose: () => {
        if (!answered) {
          resolve(false);
        }
      },
    });
  });
}

/**
 * Write what a version learned from, short (Models).
 * @param {Object} card - a model card (`number`, `support`, `head`).
 * @returns {string} for example "m2 learned from 8 examples (k-NN)."
 */
export function learnedText(card) {
  const head = t(NAMES[headKind(card)] ?? "ui.learn.head.prototype");
  return t("ui.learn.summary.learned", { model: card.number, examples: card.support?.n ?? 0, head });
}

/**
 * Write what learning again means: how many examples are new, which version it creates and what it does to the
 * suggestions (labels are never touched).
 * @param {number} newest - the number of the newest version.
 * @param {number} fresh - examples more than the newest version learned from.
 * @param {number|null} current - the current version, or null while none was chosen.
 * @returns {string} for example "5 new examples since m1. Learning again creates m2 and replaces the suggestions
 *   of the images nobody labeled; your labels are never changed."
 */
function againText(newest, fresh, current) {
  const next = newest + 1;
  const count = fresh > 0 ? t("ui.learn.again.text", { count: fresh, model: newest }) : t("ui.learn.again.none", { model: newest });
  const effect = current === null || current === newest ? t("ui.learn.again.replaces", { next }) : t("ui.learn.again.keeps", { next, current });
  return `${count} ${effect}`;
}

/**
 * Create the panel.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page (stops the polling).
 * @param {Function} options.onLearned - called with the result of the learning job when it is done (the screen
 *   reads the suggestions again).
 * @param {Function} [options.onState] - called with `{models, state}` whenever it is read (the screen shows the
 *   level filters from the first model on).
 * @param {Function} [options.getOptions] - gives more fields for the body of `POST .../learn` (variant, device,
 *   head...) when the person chose them in Models; Label and Data send none.
 * @param {Function} [options.getBlock] - gives the reason the choice made on the screen cannot learn (for example no
 *   usable family in Models), or "" when it can; a reason disables the button and is written beside it.
 * @param {boolean} [options.primary] - draw the button as the primary action (Models > Train, where it is the only one).
 * @param {boolean} [options.compact] - say in one summary what the last version learned from and what learning again
 *   does, instead of the measure line (Models, where Versions and Evaluate hold the measure).
 * @param {boolean} [options.fold] - keep the result line and the hint behind one line with a "Details" disclosure
 *   ("Model m1, 15 examples. Details"), open only while there is something to act on (new examples, a failure); Label
 *   uses it so the image comes first, most of all on a phone; with `autoLearn` the line and the row of the setting then
 *   live in the popover of `autoBar` ("Learn again on its own: Off · Set up", put it in the header), out of the page flow.
 * @param {Function} [options.onOpenVersion] - called with the number of the version a learning made when the person
 *   follows the link of the toast (Models shows it in Versions; the other screens go to Models).
 * @param {boolean} [options.toTrain] - a type of boxes learns in a job of Models > Train, not here: the button opens
 *   Train instead of asking for a learning (Data uses it).
 * @param {boolean} [options.autoLearn] - draw at the bottom of the card the row "Learn again on its own" (the switch,
 *   the number of new examples and what it is doing); Models and Label do.
 * @returns {{button: HTMLElement, card: HTMLElement, autoBar: HTMLElement|null, refresh: Function, busy: Function, latest: Function}} the
 *   button (put it in a header), the card (progress, result and hint; put it under the header), `refresh()` (read
 *   the state again; call it after labels change), `busy()` and `latest()` (the card the result line describes, the current version or else the newest, or null).
 */
export function createLearnPanel({ projectId, type, signal, onLearned, onState = () => undefined, getOptions = () => ({}), getBlock = () => "", primary = false, compact = false, fold = false, onOpenVersion = null, autoLearn = false, toTrain = false }) {
  const base = typePath(projectId, type);
  let info = null;
  let families = [];
  let learnable = null;  // null until the families are read; false for a kind with no learning family yet
  let running = null;
  let phase = null;
  let autoTimer = null;
  let failure = null;
  let failureCode = "";
  let normalId = null;  // the id of the reserved Normal class (anomaly type), to count its images

  const reason = el("span", { class: "learn-reason muted", id: `learn-reason-${projectId}` });
  const button = el("button", { type: "button", class: `btn ${primary ? "btn-primary" : "btn-secondary"} learn-button`, onclick: () => (toTrain ? openTrain() : start(false)) }, icon("sparkle"), el("span", { class: "learn-label" }));
  const wrap = el("div", { class: "learn-host" }, button, reason);
  const title = el("p", { class: "learn-title" });
  const bar = el("progress", { class: "import-bar learn-bar", max: "100", hidden: true });
  const numbers = el("span", { class: "learn-numbers" });
  const cancel = el("button", { type: "button", class: "btn btn-secondary", onclick: () => stop() }, icon("stop"), el("span"));
  const line = el("p", { class: "learn-line" });
  const hint = el("p", { class: "learn-hint", hidden: true }, el("span", { class: "learn-hint-text" }));
  const live = el("p", { class: "sr-only", role: "status" });
  const autoRow = autoLearn ? createAutoLearnRow({ base, signal, normal: type === "anomaly", onSaved: () => refresh(), onOpenVersions: (number) => openVersion(number), onLearnOnce: () => start(false) }) : null;
  const failed = el("div", { class: "notice notice-danger learn-failure", role: "alert", hidden: true });
  const working = el("div", { class: "learn-working", hidden: true }, el("div", { class: "learn-head" }, title, cancel), bar, numbers);
  const summary = el("summary", { class: "learn-summary" }, el("span", { class: "learn-summary-text" }), el("span", { class: "learn-summary-more" }));
  const folded = el("details", { class: "learn-fold", hidden: true }, summary, line, hint);
  // folded (Label): the model line and the row of the setting leave the page flow for the popover of the header bar
  const autoBar = fold && autoRow ? createAutoLearnBar({ content: [folded, autoRow.element] }) : null;
  const card = el("section", { class: `learn-card${fold ? " is-folded" : ""}`, "aria-label": t("ui.learn.card") }, working, failed, ...(fold ? (autoBar ? [] : [folded]) : [line, hint]), ...(autoRow && !autoBar ? [autoRow.element] : []), live);
  let acting = false;  // what the fold last opened for, so a choice of the person is kept until something new needs them
  card.hidden = true;
  button.setAttribute("aria-describedby", reason.id);

  /**
   * Choose the version the result line describes: the current one (the one that writes the suggestions), or the
   * newest while no version was made current.
   * @returns {Object|null} a model card, or null when there is none.
   */
  function shownModel() {
    const models = info?.models ?? [];
    return models.find((card) => card.number === info?.current) ?? models[0] ?? null;
  }

  /**
   * Write the label of the button; the anomaly type says how many Normal images it learns from.
   * @param {Object|null} newest - the newest model card, or null before the first learning.
   * @param {Object|undefined} state - the learn state of the type, when it is read.
   * @returns {string} the text of the button.
   */
  function learnLabel(newest, state) {
    if (type === "anomaly" && state) {
      const count = normalId === null ? 0 : (state.per_class[normalId] ?? 0);
      if (count === 0 && state.min_classes === 0) {  // a family that works from sentences: no count to show
        return newest ? t("ui.learn.button_again_prompts", { model: newest.number + 1 }) : t("ui.learn.button_prompts");
      }
      return newest
        ? t("ui.learn.button_again_normal", { count, shown: formatNumber(count), model: newest.number + 1 })
        : t("ui.learn.button_normal", { count, shown: formatNumber(count) });
    }
    return newest ? t("ui.learn.button_again", { model: newest.number + 1 }) : t("ui.learn.button");
  }

  /**
   * Show what the panel knows: the button and its reason, the result line and the hint to learn again.
   */
  function paint() {
    const state = info?.state;
    const newest = info?.models?.[0] ?? null;
    button.querySelector(".learn-label").textContent = toTrain ? t("ui.learn.to_train") : learnLabel(newest, state);
    const later = learnable === false;  // no family of this kind yet: the route is not called at all
    const choice = getBlock();
    const blocked = later || running !== null || !state || (!toTrain && !state.can_learn) || choice !== "";
    button.disabled = blocked;
    // what the type still misses, in its own words (the anomaly type: Normal images to learn, or to suggest)
    const missingKey = state && !toTrain ? REASON_KEYS[state.reason] : undefined;
    const missing = missingKey ? t(missingKey, { n: state.needed }) : "";
    const why = later ? t("ui.learn.reason.later") : state && !toTrain && !state.can_learn ? missing || t("ui.learn.reason.few", { ready: state.classes_ready }) : choice;
    button.title = why || (newest ? t("ui.learn.help_again", { model: newest.number + 1 }) : t("ui.learn.help"));
    if (toTrain) {
      button.title = t("ui.learn.to_train.help");
    }
    reason.textContent = why || missing;
    reason.hidden = !reason.textContent;
    working.hidden = running === null;
    cancel.lastElementChild.textContent = t("ui.learn.cancel");
    cancel.disabled = running?.stopping === true;
    const shown = shownModel();
    line.textContent = shown && !compact && !toTrain ? resultLine(shown) : "";
    line.hidden = running !== null || !line.textContent || failure !== null;
    paintFailure();
    const fresh = state?.new_since_last ?? 0;
    hint.hidden = toTrain || running !== null || !newest || !state.can_learn;
    hint.querySelector(".learn-hint-text").textContent = hint.hidden ? "" : `${compact ? learnedText(newest) : ""} ${againText(newest.number, fresh, info.current ?? null)}`.trim();
    const auto = learnable && state ? state.auto ?? null : null;
    autoRow?.update(auto);
    autoBar?.update(auto);
    card.hidden = running === null && failed.hidden && (autoBar !== null || (line.hidden && hint.hidden && (autoRow?.element.hidden ?? true)));
    if (fold) {
      paintFold(shown, fresh > 0);
    }
    card.setAttribute("aria-label", t("ui.learn.card"));
    if (running !== null && phase) {
      paintPhase();
    }
  }

  /**
   * Draw the one line of the fold and open it only while there is something to act on.
   * @param {Object|null} shown - the model card the line describes.
   * @param {boolean} fresh - true when examples came after the newest version (learning again changes something).
   */
  function paintFold(shown, fresh) {
    folded.hidden = !shown || (line.hidden && hint.hidden);
    summary.querySelector(".learn-summary-text").textContent = shown ? t("ui.learn.fold", { model: shown.number, examples: shown.support?.n ?? 0 }) : "";
    summary.querySelector(".learn-summary-more").textContent = t("ui.learn.fold.details");
    if (fresh !== acting) {
      folded.open = fresh;
      acting = fresh;
    }
  }

  /**
   * Draw the failure of the last learning: one sentence with Try again and See details (the code and the reason),
   * never the text of the error that was raised.
   */
  function paintFailure() {
    failed.hidden = failure === null || running !== null;
    if (failed.hidden) {
      failed.replaceChildren();
      return;
    }
    const again = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.learn.failure.again"), disabled: button.disabled, onclick: () => start(false) });
    const details = el("details", { class: "learn-failure-details" }, el("summary", { text: t("ui.learn.failure.details") }), el("p", { class: "mono", text: failureCode }));
    failed.replaceChildren(el("p", {}, icon("warning"), el("span", { text: ` ${failure}` })), el("div", { class: "card-actions" }, again), failureCode ? details : null);
  }

  /**
   * Draw the title and the numbers of the step that runs.
   */
  function paintPhase() {
    const { job } = phase;
    const embed = job.kind === EMBED;
    const total = job.progress?.total ?? 0;
    const download = job.state === "running" && job.progress?.unit === "bytes";
    let key = "ui.learn.phase.queued";
    if (job.state === "running") {
      if (download) {
        key = "ui.learn.phase.download";
      } else {
        key = embed ? "ui.learn.phase.embed" : total > 0 ? "ui.learn.phase.suggest" : "ui.learn.phase.learn";
      }
    }
    const text = running.stopping ? t("ui.learn.phase.stopping") : t(key);
    title.textContent = text;
    bar.hidden = !(job.state === "running" && total > 0);
    if (!bar.hidden) {
      bar.value = Math.round((100 * job.progress.done) / total);
    }
    if (download && total > 0) {
      numbers.textContent = t("ui.learn.download.progress", {
        percent: formatPercent(job.progress.done / total),
      });
    } else {
      numbers.textContent = job.state === "running" && total > 0 ? t("ui.learn.progress", { done: formatNumber(job.progress.done), total: formatNumber(total) }) : "";
    }
    if (phase.spoken !== text) {
      live.textContent = text;
      phase.spoken = text;
    }
  }

  /**
   * Read the models and the state of the type from the API.
   * @returns {Promise<void>} resolves when the panel shows them (a failed read keeps what was shown).
   */
  async function refresh() {
    try {
      if (learnable === null) {
        const answer = await api("/api/families", { quiet: true });
        families = answer.families;
        learnable = learnsKind(answer.families, type);
      }
      info = learnable ? await api(`${base}/models${modelsQuery(type, getOptions())}`, { quiet: true }) : { models: [], state: null };
      if (type === "anomaly" && learnable) {
        normalId = (await api(`${base}/classes`, { quiet: true })).find((item) => item.reserved === true)?.id ?? null;
      }
    } catch (error) {
      return;
    }
    if (!signal.aborted) {
      onState(info);
      paint();
      watchAuto();
    }
  }

  /**
   * While a learning that started on its own waits or runs, read the state again every few seconds so the row
   * shows when it ends (the same route as always, no other polling).
   */
  function watchAuto() {
    window.clearTimeout(autoTimer);
    const busy = ["queued", "running"].includes(info?.state?.auto?.state);
    if (busy && running === null && !signal.aborted) {
      autoTimer = window.setTimeout(refresh, AUTO_POLL);
    }
  }

  /**
   * Ask a running job to stop (the job ends as cancelled and keeps what it already finished).
   */
  async function stop() {
    if (running === null || running.stopping) {
      return;
    }
    running.stopping = true;
    paint();
    try {
      await api(`/api/jobs/${phase.job.id}/cancel`, { method: "POST", quiet: true });
    } catch (error) {
      /* the job may have ended in the meantime: the polling shows the outcome */
    }
  }

  /**
   * Open Models on Train (the place where a type of boxes learns).
   */
  function openTrain() {
    writeSetting(`models_tab_${projectId}`, "train");
    window.location.hash = `#/p/${projectId}/models`;
  }

  /**
   * Show the new version: the page the panel is on opens it when it can, else Models opens on Versions.
   * @param {number} number - the version.
   */
  function openVersion(number) {
    if (onOpenVersion) {
      onOpenVersion(number);
      return;
    }
    writeSetting(`models_tab_${projectId}`, "versions");
    window.location.hash = `#/p/${projectId}/models`;
  }

  /**
   * Follow a job and the one it queues after it (the embedding is followed by the learning).
   * @param {Object} first - the job the API answered.
   * @returns {Promise<Object|null>} the job that ended last, or null when the page was left.
   */
  async function follow(first) {
    let job = first;
    while (job) {
      phase = { job, spoken: phase?.spoken ?? "" };
      paint();
      const ended = await pollJob(job.id, (next) => {
        phase = { job: next, spoken: phase?.spoken ?? "" };
        paintPhase();
      }, signal);
      if (ended === null) {
        return null;
      }
      const next = ended.kind === EMBED && ended.state === "done" ? ended.result?.next_job : null;
      if (!next) {
        return ended;
      }
      job = { id: next, kind: "learn_and_suggest", state: "queued", progress: { done: 0, total: 0 } };
    }
    return null;
  }

  /**
   * Start learning (asking first for the consent when the weights have to be downloaded).
   * @param {boolean} consent - true when the person already agreed to the download.
   * @returns {Promise<void>} resolves when the learning ended, was cancelled or was refused.
   */
  async function start(consent) {
    if (running !== null || !info?.state?.can_learn) {
      return;
    }
    running = { stopping: false };
    failure = null;
    failureCode = "";
    paint();
    let ended = null;
    try {
      const job = await api(`${base}/learn`, { method: "POST", body: { ...getOptions(), consent }, quiet: true });
      ended = await follow(job);
    } catch (error) {
      running = null;
      if (error instanceof ApiError && error.code === "weights_consent_required") {
        paint();
        const chosen = getOptions();
        if (await askConsent(error.params, "ui.learn.consent.accept", variantLabel(families, chosen.family, chosen.variant))) {
          await start(true);
        }
        return;
      }
      failure = error instanceof ApiError ? errorText(error) : String(error);
      failureCode = error instanceof ApiError ? error.code : "";
    }
    await finish(ended);
  }

  /**
   * Show how a job ended: the failure or the new line, the toast and the call to the screen.
   * @param {Object|null} ended - the job that ended last, or null (refused, or the page was left).
   * @returns {Promise<void>} resolves when the panel shows the outcome.
   */
  async function finish(ended) {
    running = null;
    phase = null;
    if (signal.aborted) {
      return;
    }
    if (ended && ended.state === "failed") {
      failure = codeText(ended.error_code ?? "unknown", ended.error_params ?? {});
      failureCode = ended.error_code ?? "";
    }
    await refresh();
    paint();
    if (ended && ended.state === "done" && ended.kind === LEARN) {
      showToast(t("ui.learn.done", { model: ended.result.model }), { kind: "ok", actionLabel: t("ui.learn.see_version", { model: ended.result.model }), onAction: () => openVersion(ended.result.model) });
      onLearned(ended.result);
    } else if (ended && ended.state === "cancelled") {
      showToast(t("ui.learn.cancelled"), { kind: "info" });
    }
    if (ended && ended.state === "done" && ended.kind === EMBED && ended.result?.cancelled) {
      showToast(t("ui.learn.cancelled"), { kind: "info" });
    }
  }

  /**
   * Follow the learning (or the embedding before it) that was queued before the panel was drawn, if there is one.
   * @returns {Promise<void>} resolves when that job ended, or at once when there is none.
   */
  async function adopt() {
    const job = await findActiveJob(projectId, (item) => (item.kind === LEARN && item.params.type === type) || (item.kind === EMBED && item.params.learn_type === type));
    if (job === null || running !== null || signal.aborted) {
      return;
    }
    running = { stopping: false };
    failure = null;
    failureCode = "";
    let ended = null;
    try {
      paint();
      ended = await follow(job);
    } catch (error) {
      failure = error instanceof ApiError ? errorText(error) : String(error);
      failureCode = error instanceof ApiError ? error.code : "";
    }
    await finish(ended);
  }

  paint();
  refresh();
  adopt();
  return {
    button: wrap,
    card,
    autoBar: autoBar?.element ?? null,
    refresh,
    refreshTexts: () => {
      paint();
      autoRow?.refreshTexts();
      autoBar?.refreshTexts();
    },
    busy: () => running !== null,
    start: () => start(false),
    latest: shownModel,
  };
}
