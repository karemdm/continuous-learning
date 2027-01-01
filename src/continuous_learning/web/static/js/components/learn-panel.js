/**
 * "Learn from examples": the button, the progress card and the result line of learning a project type from its
 * examples, shared by the Label screen and the Data page.
 *
 * The button is disabled, with the reason beside it, until two classes have two examples. A click asks the API to
 * learn (`POST .../learn`), first asking whether the weights may be downloaded when needed, and whether to copy a
 * version when no label changed since it. The card follows the embedding and learning jobs and ends with one line:
 * the model, its examples and what it measured, with n. Once a model exists the button reads "Learn again (m2)" with
 * what is new and what it does to the suggestions. A job already running is followed again. Nothing here writes a label.
 * @module components/learn-panel
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { createAutoLearnBar } from "./auto-learn-bar.js";
import { createAutoLearnRow } from "./auto-learn-row.js";
import { askLearnAgain } from "./learn-again.js";
import { askCancelLearning } from "./run-clear.js";
import { readUnlabeled, readUnseen, suggestButton, suggestOnNew } from "./suggest-new.js";
import { createInstallBox } from "./install-extra.js";
import { askConsent } from "./learn-consent.js";
import { createVersionSwitch, paintFold, suggestingOf } from "./learn-fold.js";
import { registerLearnCommand } from "./learn-command.js";
import { EMBED, againText, learnLabel, learnedText, missingText, needsFirstNormal, phaseText, resultLine, shortText, stepsText, weightsLoaded } from "./learn-texts.js";
import { openTrain, trainKey } from "./learn-train.js";
import { familyToInstall, modelNote, panelOptions } from "./train-choice.js";
import { el } from "../shell/dom.js";
import { formatDuration, formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { learnsKind, variantLabel } from "../shell/families.js";
import { cancelJob, findActiveJob, findPausedJob, pollJob, projectJobs, resumeJob } from "../shell/poll.js";
import { modelsHref } from "../shell/routes.js";
import { showToast } from "../shell/toast.js";
import { ANOMALY, typePath } from "../shell/types.js";

const LEARN = "learn_and_suggest";
const TRAIN = "ml_train";  // a type of objects learns in a job of Models > Train
const MANY_IMAGES = 200;  // images nobody labeled from which the learning says it can take a while
const AUTO_POLL = 3000;  // ms between two reads of the state while a learning that started on its own runs

/**
 * Say which family the state of an anomaly type is asked for: the one chosen, since a family that works from
 * sentences needs no Normal image.
 * @param {string} type - the annotation type.
 * @param {Object} options - what `getOptions()` gives (`family`).
 * @returns {string} the query string (empty for another type or when no family is chosen yet).
 */
function modelsQuery(type, options) {
  const chosen = type === ANOMALY ? options.family : undefined;
  return chosen ? `?family=${encodeURIComponent(chosen)}` : "";
}

/**
 * Create the panel.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page (stops the polling).
 * @param {Function} options.onLearned - called with the result of the learning job when it is done (the screen
 *   reads the suggestions again).
 * @param {Function} [options.onStarted] - called when the job of a learning was queued.
 * @param {Function} [options.onState] - called with `{models, state}` whenever it is read (the screen shows the
 *   level filters from the first model on).
 * @param {Function} [options.onBusy] - called with true when a learning starts to wait or run here, false when it
 *   ended (the screen stops asking to learn first meanwhile).
 * @param {Function} [options.onPaused] - called with true when the last learning of the type was paused and can go on
 *   (the button then resumes it), false when there is none to resume (the screen says it instead of "learn first").
 * @param {Function} [options.getOptions] - gives more fields for the body of `POST .../learn` (variant, device,
 *   head...) chosen in Models; Label and Data give none and send the family and size kept from Train (`train-choice.js`).
 * @param {Function} [options.getBlock] - gives the reason the choice made on the screen cannot learn (for example no
 *   usable family in Models), or "" when it can; a reason disables the button and is written beside it.
 * @param {Function} [options.isReady] - tells whether the choice made on the screen can be sent (false: a value of
 *   it is wrong, and the screen shows what); the button then sends nothing.
 * @param {boolean} [options.primary] - draw the button as the primary action (Models > Train, where it is the only one).
 * @param {boolean} [options.compact] - say in one summary what the last version learned from and what learning again
 *   does, instead of the measure line (Models, where Versions and Evaluate hold the measure).
 * @param {boolean} [options.fold] - keep the result line and the hint behind one line with a "Details" disclosure
 *   ("Model m1, 15 examples. Details"), open only while there is something to act on (new examples, a failure); Label
 *   uses it so the image comes first, most of all on a phone; with `autoLearn` the line and the row of the setting then
 *   live in the popover of `autoBar` ("Learn again on its own: Off · Set up", put it in the header), out of the page flow.
 * @param {boolean} [options.openFold] - with `fold`, open it on its own when there is something to act on (Label); false: closed (Data).
 * @param {Function} [options.onOpenVersion] - called with the number of the version a learning made when the person
 *   follows the link of the toast (Models shows it in Versions; the other screens go to Models).
 * @param {boolean} [options.toTrain] - a type of objects (boxes, polygons and masks) learns in a job of Models > Train,
 *   not here: the button, Try again and "Learn again once" open Train instead of asking for a learning (Label and Data use it).
 * @param {boolean} [options.autoLearn] - draw at the bottom of the card the row "Learn again on its own" (the switch,
 *   the number of new examples and what it is doing); Models and Label do.
 * @param {boolean} [options.goalLine] - the screen shows the goal line of the Normal images (Label): the reason that
 *   only asks for the first Normal image stays in the tooltip of the button, so the goal line is the one number to reach.
 * @param {Function} [options.known] - gives the `GET .../models` the screen read last (Models reads it for its tabs):
 *   the first drawing and `refresh()` use it instead of reading it again; what the panel does itself (a learning that
 *   ended, Learn again on its own, Change version) still reads it. Not for a family chosen in the request (anomaly).
 * @param {Function} [options.knownUnlabeled] - gives the images nobody labeled, from the summary of the labels the screen
 *   read last (Models reads it): the panel does not read the summary again; null or undefined reads it.
 * @param {Array<Object>|null} [options.families] - the family catalogue the screen already read (`GET /api/families`):
 *   the panel uses it instead of reading the families of its kind again (Models); null reads them.
 * @param {boolean} [options.multiLabel] - the project gives each image one, several or no class: the tooltip of the
 *   button says so before the first version.
 * @param {Promise<Object[]>|null} [options.jobs] - the job list of the project the screen reads when it opens (Data):
 *   the panel finds the learning queued before it was drawn there instead of reading the list again.
 * @returns {{button: HTMLElement, card: HTMLElement, autoBar: HTMLElement|null, refresh: Function, busy: Function, latest: Function}} the
 *   button (put it in a header), the card (progress, result and hint; put it under the header), `refresh()` (read
 *   the state again; call it after labels change), `busy()` and `latest()` (the card the result line describes, the current version or else the newest, or null).
 */
export function createLearnPanel({ projectId, type, signal, onLearned, onStarted = () => undefined, onState = () => undefined, onBusy = () => undefined, onPaused = () => undefined, getOptions = null, getBlock = () => "", isReady = () => true, primary = false, compact = false, fold = false, onOpenVersion = null, autoLearn = false, toTrain = false, openFold = true, goalLine = false, known = null, knownUnlabeled = null, jobs = null, families = null, multiLabel = false }) {
  const s = createState({ projectId, type, signal, onLearned, onStarted, onState, onBusy, onPaused, getOptions, getBlock, isReady, compact, fold, onOpenVersion, toTrain, openFold, goalLine, known, knownUnlabeled, jobs, families, multiLabel });
  buildElements(s, primary, autoLearn);
  registerLearnCommand(s.button, s.reason, () => act(s), signal);
  paint(s);
  refresh(s, false);
  adopt(s);
  document.addEventListener("cl:queue", () => adoptQueued(s), { signal });  // a learning queued by the command line or another tab
  return {
    button: s.wrap,
    card: s.card,
    autoBar: s.autoBar?.element ?? null,
    refresh: () => refresh(s, false),
    refreshTexts: () => refreshTexts(s),
    busy: () => s.running !== null,
    start: () => act(s),
    latest: () => shownModel(s),
    unseen: () => s.unseen,
    suggest: () => suggestUnseen(s),
    showFailure: (text, code) => showFailure(s, text, code),
  };
}

/**
 * Make the state of the panel.
 * @param {Object} options - the options of `createLearnPanel`.
 * @returns {Object} the state: `learnable` is null until the families are read (false for a kind with no learning
 *   family yet), `normalId` the id of the reserved Normal class (anomaly type, to count its images), `acting` what
 *   the fold last opened for (a choice of the person is kept until something new needs them) and `paused` the paused
 *   learning the button resumes (null when there is none).
 */
function createState(options) {
  const { families } = options;
  const s = { ...options, base: typePath(options.projectId, options.type), info: null, families: families ?? [], learnable: families ? learnsKind(families, options.type) : null };
  return Object.assign(s, { running: null, phase: null, autoTimer: null, failure: null, failureCode: "", normalId: null, acting: false, paused: null, unlabeled: 0, discarding: false });
}

/**
 * Build the button, the card and their parts into the state.
 * @param {Object} s - the state of the panel.
 * @param {boolean} primary - draw the button as the primary action.
 * @param {boolean} autoLearn - draw the row "Learn again on its own".
 */
function buildElements(s, primary, autoLearn) {
  s.reason = el("span", { class: "learn-reason muted", id: `learn-reason-${s.projectId}` });
  s.button = el("button", { type: "button", class: `btn ${primary ? "btn-primary" : "btn-secondary"} learn-button`, onclick: () => act(s) }, icon("sparkle"), el("span", { class: "learn-label" }));
  s.restart = el("button", { type: "button", class: "btn btn-secondary learn-restart", hidden: true, onclick: () => act(s, true) }, el("span"));
  s.wrap = el("div", { class: "learn-host" }, s.button, s.restart, s.reason);
  s.title = el("p", { class: "learn-title", id: `learn-title-${s.projectId}` });
  s.bar = el("progress", { class: "import-bar learn-bar", max: "100", hidden: true, "aria-labelledby": s.title.id });
  s.numbers = el("span", { class: "learn-numbers" });
  s.cancel = el("button", { type: "button", class: "btn btn-secondary", onclick: () => stop(s) }, icon("pause"), el("span"));
  s.discard = el("button", { type: "button", class: "btn btn-secondary", onclick: () => discard(s) }, icon("close"), el("span"));
  s.line = el("p", { class: "learn-line" });
  s.hint = el("p", { class: "learn-hint", hidden: true }, el("span", { class: "learn-hint-text" }));
  s.unseen = null;  // the answering version and the images it has not suggested for (see `readUnseen`)
  s.live = el("p", { class: "sr-only", role: "status" });
  s.autoRow = autoLearn ? createAutoLearnRow({ base: s.base, signal: s.signal, normal: s.type === ANOMALY, onSaved: () => refresh(s), onOpenVersions: (number) => openVersion(s, number), onLearnOnce: () => act(s) }) : null;
  s.failed = el("div", { class: "notice notice-danger learn-failure", role: "alert", hidden: true });
  s.working = el("div", { class: "learn-working", hidden: true }, el("div", { class: "learn-head" }, s.title, el("div", { class: "learn-stops" }, s.cancel, s.discard)), s.bar, s.numbers);
  s.summary = el("summary", { class: "learn-summary" }, el("span", { class: "learn-summary-text" }), el("span", { class: "learn-summary-more" }));
  s.folded = el("details", { class: "learn-fold" }, s.summary, s.line, s.hint);
  s.switcher = createVersionSwitch({ base: s.base, signal: s.signal, families: () => s.families, onChanged: () => changed(s) });
  s.foldRow = el("div", { class: "learn-fold-row", hidden: true }, s.folded, s.switcher.element);  // Change version
  // folded (Label): the model line and the row of the setting leave the page flow for the popover of the header bar
  s.autoBar = s.fold && s.autoRow ? createAutoLearnBar({ content: [s.foldRow, s.autoRow.element] }) : null;
  const parts = [...(s.fold ? (s.autoBar ? [] : [s.foldRow]) : [s.line, s.hint]), ...(s.autoRow && !s.autoBar ? [s.autoRow.element] : [])];
  s.card = el("section", { class: `learn-card${s.fold ? " is-folded" : ""}`, "aria-label": t("ui.learn.card") }, s.working, s.failed, ...parts, s.live);
  s.card.hidden = true;
  s.button.setAttribute("aria-describedby", s.reason.id);
}

/**
 * Write the texts again (after a language change).
 * @param {Object} s - the state of the panel.
 */
function refreshTexts(s) {
  paint(s);
  s.autoRow?.refreshTexts();
  s.autoBar?.refreshTexts();
}

/**
 * Choose the version the result line describes: the current one (the one that writes the suggestions), or the
 * newest while no version was made current.
 * @param {Object} s - the state of the panel.
 * @returns {Object|null} a model card, or null when there is none.
 */
function shownModel(s) {
  const models = s.info?.models ?? [];
  return models.find((card) => card.number === suggestingOf(s.info)) ?? models[0] ?? null;
}

/**
 * Say what Learn does, for the tooltip of the button: learn again with the next number, or what the first learning
 * suggests in this project (one class, one or several, or which images look abnormal).
 * @param {Object} s - the state of the panel (`type`, `multiLabel`).
 * @param {Object|null} newest - the newest model card.
 * @returns {string} the sentence.
 */
function helpText(s, newest) {
  if (newest) {
    return t("ui.learn.help_again", { model: newest.number + 1 });
  }
  return t(s.type === ANOMALY ? "ui.learn.help_anomaly" : s.multiLabel ? "ui.learn.help_multi" : "ui.learn.help");
}

/**
 * Draw the button: its label, whether it is off, and the reason beside it.
 * @param {Object} s - the state of the panel.
 * @param {Object|undefined} state - the learn state of the type, when it is read.
 * @param {Object|null} newest - the newest model card.
 */
function paintButton(s, state, newest) {
  const { button, reason, toTrain } = s;
  s.restart.hidden = !resumes(s);
  if (resumes(s)) {
    paintResume(s, state);
    return;
  }
  const unknown = s.info === null;  // the versions are not read yet: no label that could be wrong
  const trainLabel = newest ? t("ui.learn.button_again") : t(trainKey(s.type));  // a version exists: the same words as Models > Train
  button.querySelector(".learn-label").textContent = unknown ? t("ui.loading") : toTrain ? trainLabel : learnLabel(s, newest, state);
  const later = s.learnable === false;  // no family of this kind yet: the route is not called at all
  const choice = s.getBlock();
  button.disabled = later || s.running !== null || !state || (!toTrain && !state.can_learn) || choice !== "";
  const missing = state && !toTrain ? missingText(state) : "";
  const blocked = !later && state && !toTrain && !state.can_learn;
  const why = later ? t("ui.learn.reason.later") : blocked ? missing || shortText(state) : choice;
  // below the Normal images of the suggestions, the button says that it learns without suggesting
  button.title = unknown ? "" : [why || missing || helpText(s, newest), modelNote(s)].filter(Boolean).join(" ");
  if (toTrain && !unknown) {
    button.title = t(`${trainKey(s.type)}.help`);
  }
  // the goal line of Label already gives the Normal images the suggestions need: one number on screen
  const counted = state && (needsFirstNormal(state) || state.reason === "need_normal_for_suggestions");
  // the goal line of Label also names the classes short of examples: beside the button only what is needed, whole
  const told = s.goalLine && blocked && !missing ? shortText(state, false) : why;
  const said = s.goalLine && counted ? "" : told || missing;
  const many = !later && !blocked && !toTrain && s.unlabeled >= MANY_IMAGES ? t("ui.learn.many_images", { count: formatNumber(s.unlabeled) }) : "";
  reason.textContent = said || many;
  reason.title = said ? why || missing : many;  // the whole sentence: Data may end the line in an ellipsis
  reason.hidden = !reason.textContent;
}

/**
 * Tell whether the button resumes a paused learning: one is paused and nothing runs here.
 * @param {Object} s - the state of the panel.
 * @returns {boolean} true while Resume is the action of the button.
 */
function resumes(s) {
  return s.paused !== null && s.running === null;
}

/**
 * Draw the button as Resume of the paused learning, with Start over beside it and the reason that says why.
 * @param {Object} s - the state of the panel.
 * @param {Object|undefined} state - the learn state of the type, when it is read.
 */
function paintResume(s, state) {
  const { button, reason, restart } = s;
  button.querySelector(".learn-label").textContent = t("ui.learn.resume");
  button.disabled = false;
  button.title = reason.title = reason.textContent = t("ui.learn.resume_reason");
  reason.hidden = false;
  restart.lastElementChild.textContent = t("ui.learn.start_over");
  restart.title = t("ui.learn.start_over_help");
  restart.disabled = s.learnable === false || !state || (!s.toTrain && !state.can_learn) || s.getBlock() !== "";
}

/**
 * Offer the suggestion on the images the answering version has not seen: next to the Learn button when the model line is
 * folded away (Label), else in the hint.
 * @param {Object} s - the state of the panel.
 * @param {HTMLElement} hint - the hint under the model line.
 */
function paintSuggest(s, hint) {
  s.wrap.querySelector(".learn-suggest")?.remove();
  hint.querySelector(".learn-suggest")?.remove();
  const shown = s.unseen && s.running === null && (s.fold || !hint.hidden);
  if (shown) {
    const button = suggestButton(s.unseen, () => suggestUnseen(s));
    button.classList.add("learn-suggest", "btn-sm");
    (s.fold ? s.wrap : hint).append(button);
  }
}

/**
 * Show what the panel knows: the button and its reason, the result line and the hint to learn again.
 * @param {Object} s - the state of the panel.
 */
function paint(s) {
  const { info, running, line, hint, card } = s;
  const state = info?.state;
  const newest = info?.models?.[0] ?? null;
  paintButton(s, state, newest);
  if (s.wasBusy !== (running !== null)) {  // the screen says no "learn first" while a learning runs
    s.wasBusy = running !== null;
    s.onBusy(s.wasBusy);
  }
  if (s.wasPaused !== resumes(s)) {  // nor while one waits to be resumed
    s.wasPaused = resumes(s);
    s.onPaused(s.wasPaused);
  }
  s.working.hidden = running === null;
  s.cancel.lastElementChild.textContent = t("ui.learn.pause");
  s.cancel.disabled = stopping(s);
  s.discard.lastElementChild.textContent = t("ui.models.run.cancel");
  s.discard.title = t("ui.models.run.cancel_help");
  s.discard.disabled = stopping(s);
  const shown = shownModel(s);
  line.textContent = shown && !s.compact && !s.toTrain ? resultLine(shown, s.fold) : "";
  line.hidden = running !== null || !line.textContent || s.failure !== null;
  paintFailure(s);
  const fresh = state?.new_since_last ?? 0;
  hint.hidden = s.toTrain || running !== null || !newest || !state.can_learn;
  hint.querySelector(".learn-hint-text").textContent = hint.hidden ? "" : `${s.compact ? learnedText(newest) : ""} ${againText(newest.number, fresh, info.current ?? null, info.suggesting ?? null)}`.trim();
  paintSuggest(s, hint);
  if (info !== null) {  // before the state is read the bar keeps its room unseen (see `createAutoLearnBar`)
    const auto = s.learnable && state && state.auto ? { ...state.auto, first: state.latest == null } : null;
    s.autoRow?.update(auto);
    s.autoBar?.update(auto);
  }
  card.hidden = running === null && s.failed.hidden && (s.autoBar !== null || (line.hidden && hint.hidden && (s.autoRow?.element.hidden ?? true)));
  if (s.fold) {
    paintFold(s, shown, fresh > 0);
  }
  card.setAttribute("aria-label", t("ui.learn.card"));
  if (running !== null && s.phase) {
    paintPhase(s);
  } else {
    s.live.textContent = "";  // the step said last no longer holds once nothing runs
  }
}

/**
 * Draw the failure of the last learning: one sentence with Try again and See details (the code and the reason),
 * never the text of the error that was raised.
 * @param {Object} s - the state of the panel.
 */
function paintFailure(s) {
  const { failed, failure, failureCode } = s;
  failed.hidden = failure === null || s.running !== null;
  if (failed.hidden) {
    failed.replaceChildren();
    return;
  }
  const again = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.retry"), disabled: s.button.disabled, onclick: () => act(s) });
  const close = el("button", { type: "button", class: "btn btn-ghost btn-sm learn-failure-close", "aria-label": t("ui.close"), title: t("ui.close"), onclick: () => dismissFailure(s) }, icon("close"));
  const details = el("details", { class: "learn-failure-details" }, el("summary", { text: t("ui.learn.failure.details") }), el("p", { class: "mono", text: failureCode }));
  const missing = failureCode === "family_not_installed" ? familyToInstall(s) : null;
  const install = missing ? createInstallBox({ family: missing, signal: s.signal, onInstalled: () => installed(s) }) : null;
  const actions = el("div", { class: "card-actions" }, install ?? again);
  failed.replaceChildren(close, el("p", {}, icon("warning"), el("span", { text: ` ${failure}` })), actions, failureCode ? details : null);
}

/**
 * Learn once the family the failure offered to install is ready: the catalogue is read again first.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when the learning ended.
 */
async function installed(s) {
  Object.assign(s, { learnable: null, failure: null, failureCode: "" });
  await refresh(s);
  await start(s, false);
}

/**
 * Show the failure of a learning this panel did not follow (it failed while the person was on another page), with
 * Try again, unless a learning runs or another failure is shown.
 * @param {Object} s - the state of the panel.
 * @param {string} text - the sentence of the failure.
 * @param {string} code - the error code, for See details.
 */
function showFailure(s, text, code) {
  if (s.running !== null || s.failure !== null) {
    return;
  }
  Object.assign(s, { failure: text, failureCode: code });
  paint(s);
}

/**
 * Close the failure of the last learning (it also goes when the next learning starts).
 * @param {Object} s - the state of the panel.
 */
function dismissFailure(s) {
  Object.assign(s, { failure: null, failureCode: "" });
  paint(s);
}

/**
 * Draw the title and the numbers of the step that runs.
 * @param {Object} s - the state of the panel.
 */
function paintPhase(s) {
  const { job } = s.phase;
  const total = job.progress?.total ?? 0;
  const running = job.state === "running" && total > 0;
  const loading = weightsLoaded(job.progress);  // the weights are in: nothing to count, the title says "Loading the model"
  const text = stopping(s) ? t("ui.learn.phase.pausing") : phaseText(job);
  s.title.textContent = text;
  s.title.title = text;  // the one-line strip of Label may cut it
  s.bar.hidden = !running || loading;
  if (!s.bar.hidden) {
    s.bar.value = Math.round((100 * job.progress.done) / total);
  }
  if (!running || loading) {
    s.numbers.textContent = "";
  } else if (job.progress.unit === "bytes") {
    s.numbers.textContent = t("ui.learn.download.progress", { percent: formatPercent(job.progress.done / total) });
  } else {
    s.numbers.textContent = withTimeLeft(progressText(s, job.progress), job);
  }
  if (s.phase.spoken !== text) {
    s.live.textContent = text;
    s.phase.spoken = text;
  }
}

/**
 * Add the time left the queue estimated to the numbers of a step, as Activity says it.
 * @param {string} numbers - the numbers of the step ("9 of 31").
 * @param {{progress: {unit?: string}, eta_seconds?: number|null}} job - the job that runs.
 * @returns {string} the numbers and the time left ("9 of 31 · up to about 19 min left"), or the numbers alone while
 *   there is no estimate or the steps of a training already give one.
 */
function withTimeLeft(numbers, job) {
  if (job.progress.unit === "steps" || typeof job.eta_seconds !== "number") {
    return numbers;
  }
  return `${numbers} · ${t("ui.models.run.left", { time: formatDuration(job.eta_seconds) })}`;
}

/**
 * Write the numbers of the step that runs: the steps of a training with the time left, else "31 of 200".
 * @param {Object} s - the state of the panel (`phase.first` remembers when the steps were first seen).
 * @param {{done: number, total: number, unit?: string}} progress - the progress of the job.
 * @returns {string} the text.
 */
function progressText(s, progress) {
  if (progress.unit !== "steps") {
    return t("ui.learn.progress", { done: formatNumber(progress.done), total: formatNumber(progress.total) });
  }
  const first = s.phase.first;
  if (!first || progress.done < first.done) {
    s.phase.first = { at: Date.now(), done: progress.done };
  }
  return stepsText(progress, s.phase.first, Date.now());
}

/**
 * Read the models and the state of the type from the API.
 * @param {Object} s - the state of the panel.
 * @param {boolean} [fresh=true] - read them even when the screen gives the ones it read (`known`).
 * @returns {Promise<void>} resolves when the panel shows them (a failed read keeps what was shown).
 */
async function refresh(s, fresh = true) {
  const { base, type } = s;
  try {
    if (s.learnable === null) {
      const answer = await api(`/api/families?functionality=${type}`, { quiet: true });  // only the families of this kind
      s.families = answer.families;
      s.learnable = learnsKind(answer.families, type);
    }
    const query = modelsQuery(type, panelOptions(s));
    const known = fresh || query !== "" ? null : s.known?.();
    s.info = s.learnable ? known ?? await api(`${base}/models${query}`, { quiet: true }) : { models: [], state: null };
    s.unseen = s.learnable ? await readUnseen(base, s.info) : null;
    s.unlabeled = s.learnable && !s.toTrain ? (s.knownUnlabeled?.() ?? await readUnlabeled(base)) : 0;
    s.paused = s.learnable ? await findPausedJob(s.projectId, (item) => ownJob(s, item)) : null;
    if (type === ANOMALY && s.learnable) {
      s.normalId = (await api(`${base}/classes`, { quiet: true })).classes.find((item) => item.reserved === true)?.id ?? null;
    }
  } catch (error) {
    return;
  }
  if (!s.signal.aborted) {
    s.onState(s.info);
    paint(s);
    watchAuto(s);
  }
}

/**
 * While a learning that started on its own waits or runs, read the state again every few seconds so the row
 * shows when it ends (the same route as always, no other polling).
 * @param {Object} s - the state of the panel.
 */
function watchAuto(s) {
  window.clearTimeout(s.autoTimer);
  const busy = ["queued", "running"].includes(s.info?.state?.auto?.state);
  if (busy && s.running === null && !s.signal.aborted) {
    s.autoTimer = window.setTimeout(() => refresh(s), AUTO_POLL);
  }
}

/**
 * Tell whether a cancel was asked for the job that runs (the API says so on the job).
 * @param {Object} s - the state of the panel.
 * @returns {boolean} true while the job is being cancelled.
 */
function stopping(s) {
  return s.running !== null && s.phase?.job.cancel_requested === true;
}

/**
 * Cancel the running learning after a confirmation: it stops now and its run is deleted (Pause keeps it).
 * @param {Object} s - the state of the panel.
 */
function discard(s) {
  if (s.running !== null && s.phase !== null && !stopping(s)) {
    askCancelLearning(s.base, s.phase.job.id, () => refresh(s), () => { s.discarding = true; });
  }
}

/**
 * Pause a running job: it ends as cancelled, keeps what it already finished, and Resume goes on from there.
 * @param {Object} s - the state of the panel.
 */
async function stop(s) {
  if (s.running === null || s.phase === null || stopping(s)) {
    return;
  }
  try {
    const job = await cancelJob(s.phase.job.id);
    if (job && s.phase?.job.id === job.id) {
      setPhase(s, job);
      paint(s);
    }
  } catch (error) {
    /* the job may have ended in the meantime: the polling shows the outcome */
  }
}

/**
 * Do what the button says: resume the paused learning, open Train for a type of objects, else ask for a learning
 * (none while a value is wrong).
 * @param {Object} s - the state of the panel.
 * @param {boolean} [fresh=false] - start a new learning even when one is paused (Start over).
 */
function act(s, fresh = false) {
  if (!fresh && resumes(s)) {
    resume(s);
    return;
  }
  if (!s.toTrain && !s.isReady()) {
    return;
  }
  if (!s.toTrain) {
    start(s, false);
    return;
  }
  Object.assign(s, { failure: null, failureCode: "" });
  openTrain(s.projectId);
}

/**
 * Show a version: the page the panel is on opens it when it can, else Models opens its card on Versions.
 * @param {Object} s - the state of the panel.
 * @param {number} number - the version.
 */
function openVersion(s, number) {
  if (s.onOpenVersion) {
    s.onOpenVersion(number);
    return;
  }
  window.location.hash = modelsHref(s.projectId, "versions", { version: String(number) });
}

/**
 * Read the models again after Change version made another version current, and let the screen read the suggestions.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when the panel shows the new current version.
 */
async function changed(s) {
  await refresh(s);
  s.onLearned(null);
}

/**
 * Keep a new read of the job that runs.
 * @param {Object} s - the state of the panel.
 * @param {Object} job - the job as read.
 * @param {boolean} [draw=false] - also draw its title and numbers.
 */
function setPhase(s, job, draw = false) {
  s.phase = { job, spoken: s.phase?.spoken ?? "", first: s.phase?.job?.id === job.id ? s.phase.first ?? null : null };
  if (draw) {
    paintPhase(s);
  }
}

/**
 * Follow a job and the one it queues after it (the embedding is followed by the learning).
 * @param {Object} s - the state of the panel.
 * @param {Object} first - the job the API answered.
 * @returns {Promise<Object|null>} the job that ended last, or null when the page was left.
 */
async function follow(s, first) {
  let job = first;
  while (job) {
    setPhase(s, job);
    paint(s);
    const ended = await pollJob(job.id, (next) => setPhase(s, next, true), s.signal);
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
 * Keep the failure of an error for the card.
 * @param {Object} s - the state of the panel.
 * @param {Error} error - the error.
 */
function keepFailure(s, error) {
  if (s.discarding && error instanceof ApiError && error.status === 404) {
    return;  // the learning that was canceled is deleted: the poll no longer finds it
  }
  s.failure = error instanceof ApiError ? errorText(error) : String(error);
  s.failureCode = error instanceof ApiError ? error.code : "";
}

/**
 * Start learning (asking first for the consent when the weights have to be downloaded).
 * @param {Object} s - the state of the panel.
 * @param {boolean} consent - true when the person already agreed to the download.
 * @param {boolean} [again] - true when the person chose to learn again although no label changed.
 * @returns {Promise<void>} resolves when the learning ended, was cancelled or was refused.
 */
async function start(s, consent, again = false) {
  if (s.running !== null || !s.info?.state?.can_learn) {
    return;
  }
  Object.assign(s, { running: {}, failure: null, failureCode: "" });
  paint(s);
  let ended = null;
  try {
    const job = await api(`${s.base}/learn`, { method: "POST", body: { ...panelOptions(s), consent, again }, quiet: true });
    s.onStarted();
    ended = await follow(s, job);
  } catch (error) {
    s.running = null;
    const asked = error instanceof ApiError && ["weights_consent_required", "nothing_new"].includes(error.code);
    if (asked) {
      paint(s);
      const chosen = panelOptions(s);
      const weights = error.code === "weights_consent_required";
      const answer = await (weights ? askConsent(error.params, "ui.learn.consent.accept", error.params?.label || variantLabel(s.families, chosen.family, chosen.variant)) : askLearnAgain(error.params, s.unseen));
      if (answer === "suggest") {
        await suggestUnseen(s);
      } else if (answer) {
        await start(s, consent || weights, again || !weights);
      }
      return;
    }
    keepFailure(s, error);
  }
  await finish(s, ended);
}

/**
 * Resume the paused learning where it stopped and follow it as one started here; a refusal (it can no longer go on)
 * shows as a toast and the panel reads the jobs again.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when the learning ended or was refused.
 */
async function resume(s) {
  const { paused } = s;
  Object.assign(s, { running: {}, paused: null, failure: null, failureCode: "" });
  paint(s);
  let ended = null;
  try {
    const job = await resumeJob(paused.id);
    s.onStarted();
    ended = await follow(s, job);
  } catch (error) {
    ended = null;  // the request already said why
  }
  await finish(s, ended);
}

/**
 * Ask the current version to suggest for the images it has not seen, then read the versions again.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when the job was accepted (a refusal is shown by the request).
 */
async function suggestUnseen(s) {
  try {
    await suggestOnNew(s.base, s.unseen.model);
  } catch {
    return;  // the request already showed why
  }
  await refresh(s);
}

/**
 * Show how a job ended: the failure or the new line, the toast and the call to the screen.
 * @param {Object} s - the state of the panel.
 * @param {Object|null} ended - the job that ended last, or null (refused, or the page was left).
 * @returns {Promise<void>} resolves when the panel shows the outcome.
 */
async function finish(s, ended) {
  s.discarding = false;
  s.running = null;
  s.phase = null;
  if (s.signal.aborted) {
    return;
  }
  if (ended && ended.state === "failed") {
    s.failure = codeText(ended.error_code ?? "unknown", ended.error_params ?? {});
    s.failureCode = ended.error_code ?? "";
  }
  await refresh(s);
  paint(s);
  if (ended && ended.state === "done" && ended.kind === LEARN) {
    showToast(t("ui.learn.done", { model: ended.result.model }), { kind: "ok", actionLabel: t("ui.learn.see_version", { model: ended.result.model }), onAction: () => openVersion(s, ended.result.model) });
    s.onLearned(ended.result);
  } else if (ended && ended.state === "cancelled") {
    showToast(t(ended.resumable ? "ui.learn.paused" : "ui.learn.cancelled"), { kind: "info" });
  }
  if (ended && ended.state === "done" && ended.kind === EMBED && ended.result?.cancelled) {
    showToast(t("ui.learn.cancelled"), { kind: "info" });
  }
}

/**
 * Tell whether a job of the project is a learning of the type of the panel.
 * @param {Object} s - the state of the panel.
 * @param {Object} item - a job of the project.
 * @returns {boolean} true for its learning, the embedding before it, or its training when the type learns in Train.
 */
function ownJob(s, item) {
  const { type } = s;
  if (item.kind === EMBED) {
    return item.params.learn_type === type;
  }
  return item.params.type === type && (item.kind === LEARN || (s.toTrain && item.kind === TRAIN));
}

/**
 * Follow the learning (or the embedding before it, or the training of Train) that was queued before the panel was
 * drawn, if there is one.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when that job ended, or at once when there is none.
 */
async function adopt(s) {
  const job = await findActiveJob(s.projectId, (item) => ownJob(s, item), s.jobs);
  if (job === null || s.running !== null || s.signal.aborted) {
    return;
  }
  Object.assign(s, { running: {}, failure: null, failureCode: "" });
  let ended = null;
  try {
    paint(s);
    ended = await follow(s, job);
  } catch (error) {
    keepFailure(s, error);
  }
  await finish(s, ended);
}

/**
 * Follow a learning that was queued elsewhere (the command line, another tab) once the queue changes, so the button
 * does not offer to resume an older run beside it.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when that job ended, or at once when nothing runs here and none was queued.
 */
async function adoptQueued(s) {
  if (s.running !== null || s.signal.aborted) {
    return;
  }
  s.jobs = projectJobs(s.projectId, true);
  await adopt(s);
}
