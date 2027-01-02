/**
 * Compare two versions: pick the one compared against (A) and the one judged (B), and read the verdict of the paired
 * group bootstrap on the reference images both answered: Better, No clear difference, Worse or Not enough data, always
 * with n, the number of near-duplicate groups and the interval of the difference. The panel follows `result.primary`:
 * the macro-F1 for classification, the image AUROC for the anomaly type, mAP50 for boxes, the mask mAP50 for separate
 * objects and the mIoU for the class of each pixel (with the difference bar, the table per class, the notices and the
 * recall at the saved thresholds). A comparison of boxes that takes longer runs as a job: the strip shows its progress
 * and Cancel, and the result replaces it in place. The verdict never promotes anything: only a person makes a version
 * current, and the sentence says so.
 * @module components/compare-panel
 */

import { ApiError, api, errorText, quietly } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { hotkeyLabel, isHotkey } from "../shell/hotkeys.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { measureStatus } from "../shell/measure.js";
import { FINISHED_STATES, cancelJob, pollJob } from "../shell/poll.js";
import { CLASSIFICATION } from "../shell/types.js";
import { createCompareGroups, hideCompareGroups, showCompareGroups } from "./compare-groups.js";
import { drawVerdict } from "./compare-verdict.js";
import { reserveLink } from "./reserve-link.js";
import { versionName } from "./version-card.js";

// the sentence over the two lists, by annotation type (the types of boxes, polygons and masks share one)
const INTRO_TEXT = { classification: "ui.models.compare.intro", anomaly: "ui.models.compare.intro_anomaly", segmentation: "ui.models.compare.intro_segmentation" };

/**
 * Draw the strip of a comparison that is running: its progress and Cancel (Cancelling once a cancel was asked),
 * in the place of the verdict.
 * @param {Object|null} job - the job as the API gives it (null before it is queued).
 * @param {Function|null} onCancel - called when Cancel is pressed (no button without it).
 * @returns {HTMLElement} the working strip.
 */
function workingStrip(job, onCancel) {
  const cancelling = job?.cancel_requested === true;
  const total = job?.progress?.total ?? 0;
  const done = Math.min(job?.progress?.done ?? 0, total);
  const text = total > 0 ? t("ui.models.compare.working_class", { i: formatNumber(Math.min(done + 1, total)), n: formatNumber(total) }) : t("ui.models.compare.working");
  const bar = total > 0 ? el("progress", { class: "compare-progress", max: String(total), value: String(done), "aria-hidden": "true" }) : null;
  const cancel = onCancel ? el("button", { type: "button", class: "btn btn-secondary", disabled: cancelling, onclick: onCancel, text: t(cancelling ? "ui.models.compare.cancelling" : "ui.models.compare.cancel") }) : null;
  return el("div", { class: "compare-strip compare-strip-working", "aria-busy": "true" }, icon("hourglass"), el("div", { class: "compare-strip-text" }, el("span", { role: "status", text }), bar), cancel);
}

/**
 * Build the state of the panel: what the page knows, the pair, the last request and the elements.
 * @param {Object} ctx - what the page knows (see `createComparePanel`).
 * @returns {Object} the state.
 */
function createState(ctx) {
  // asked: the pair and the versions of the last request (the same one is not sent again)
  // following: stops following the job of the previous pair
  const s = { ctx, a: null, b: null, token: 0, asked: "", following: null };
  s.selectA = el("select", { class: "input", id: "compare-a", onchange: () => change(s) });
  s.selectB = el("select", { class: "input", id: "compare-b", onchange: () => change(s) });
  const swap = el("button", { type: "button", class: "btn btn-ghost compare-swap", "aria-label": t("ui.models.compare.swap"), "aria-keyshortcuts": hotkeyLabel("compare.swap").replaceAll(" + ", "+"), title: `${t("ui.models.compare.swap")} (${hotkeyLabel("compare.swap")})`, onclick: () => swapPair(s) }, icon("redo"));
  s.result = el("div", { class: "compare-out" });
  s.intro = el("p", { class: "muted" });
  s.groups = createCompareGroups(ctx.project, ctx.base);
  s.element = el("section", { class: "models-section compare-section", "aria-labelledby": "compare-title", onkeydown: (event) => onKey(s, event) }, el("h2", { id: "compare-title", text: t("ui.models.compare.title") }), s.intro, el("div", { class: "compare-pick" }, el("div", { class: "field" }, el("label", { class: "field-label", for: "compare-a", text: t("ui.models.compare.against") }), s.selectA), swap, el("div", { class: "field" }, el("label", { class: "field-label", for: "compare-b", text: t("ui.models.compare.judged") }), s.selectB)), s.result, s.groups.element);
  return s;
}

/**
 * Swap A and B with the X key when the focus is in the section (never in a field or a list; the key is declared in
 * `shell/key-catalog.js`, so Settings can change it).
 * @param {Object} s - the state of the panel.
 * @param {KeyboardEvent} event - the key.
 */
function onKey(s, event) {
  if (isHotkey("compare.swap", event)) {
    event.preventDefault();
    swapPair(s);
  }
}

/**
 * Swap the version compared against and the one judged, and compare.
 * @param {Object} s - the state of the panel.
 */
function swapPair(s) {
  [s.selectA.value, s.selectB.value] = [s.selectB.value, s.selectA.value];
  change(s);
}

/**
 * Fill both lists with the versions.
 * @param {Object} s - the state of the panel.
 */
function fill(s) {
  const { ctx, a, b } = s;
  const cards = ctx.info().models;
  const kind = cards.find((card) => card.type)?.type ?? CLASSIFICATION;
  s.intro.textContent = t(INTRO_TEXT[kind] ?? "ui.models.compare.intro_boxes");
  s.intro.title = kind === "classification" ? t("ui.models.macro_help") : "";
  const [first, second] = [a ?? cards[0]?.number, b ?? cards.find((card) => card.number !== (a ?? cards[0]?.number))?.number ?? cards[0]?.number];
  for (const [select, value] of [[s.selectA, first], [s.selectB, second]]) {
    select.replaceChildren(...cards.map((card) => el("option", { value: String(card.number), text: `m${card.number} · ${versionName(card, ctx.families)}` })));
    select.value = String(value ?? "");
  }
  keepApart(s);
}

/**
 * Switch off, in each list, the version the other one has picked: a version is never compared with itself.
 * @param {Object} s - the state of the panel.
 */
function keepApart(s) {
  for (const [select, other] of [[s.selectA, s.selectB], [s.selectB, s.selectA]]) {
    for (const option of select.options) {
      option.disabled = option.value === other.value && select.options.length > 1;
    }
  }
}

/**
 * Send the comparison of the pair again, even when it is the one asked last (Try again).
 * @param {Object} s - the state of the panel.
 */
function retry(s) {
  s.asked = "";
  change(s);
}

/**
 * Show that a comparison could not be made, with a way to try again unless the pair can never be compared.
 * @param {Object} s - the state of the panel.
 * @param {unknown} error - what went wrong.
 */
function showFailure(s, error) {
  const reason = error instanceof ApiError ? errorText(error) : String(error);
  const final = error instanceof ApiError && error.code === "models_not_comparable";
  const again = el("button", { type: "button", class: "btn btn-secondary", text: t("ui.retry"), onclick: () => retry(s) });
  const fix = final && error.params?.reason === "no_common_reference" ? reserveLink() : null;  // images kept to measure fix it
  s.result.replaceChildren(el("div", { class: "compare-failed", role: "alert" }, el("p", { class: "pick-reason" }, final ? reason : `${t("ui.models.compare.failed")} ${reason}`, fix ? " " : null, fix), final ? null : again));
}

/**
 * Show that the comparison was cancelled, with a way to start it again.
 * @param {Object} s - the state of the panel.
 */
function showCancelled(s) {
  s.asked = "";
  s.result.replaceChildren(el("div", { class: "compare-failed", role: "status" }, el("p", { class: "muted", text: t("ui.models.compare.cancelled") }), el("button", { type: "button", class: "btn btn-secondary", text: t("ui.retry"), onclick: () => change(s) })));
}

/**
 * Ask the job of a comparison to stop; the strip draws the job the cancel gives back, which says so.
 * @param {Object} s - the state of the panel.
 * @param {string} jobId - the job followed.
 * @param {number} mine - the request number.
 */
function cancelCompare(s, jobId, mine) {
  quietly(cancelJob(jobId).then((job) => job && showProgress(s, mine, job)));
}

/**
 * Draw the progress of the job of a comparison while it is the one asked last and still runs.
 * @param {Object} s - the state of the panel.
 * @param {number} mine - the request number.
 * @param {Object} update - the job as the API gives it now.
 */
function showProgress(s, mine, update) {
  if (mine === s.token && !FINISHED_STATES.includes(update.state)) {
    s.result.replaceChildren(workingStrip(update, () => cancelCompare(s, update.id, mine)));
  }
}

/**
 * Follow the job of a comparison of boxes to its end.
 * @param {Object} s - the state of the panel.
 * @param {Object} job - the queued job.
 * @param {number} mine - the request number (a newer one wins).
 * @returns {Promise<boolean>} true when it is done (its result is now kept), false when the pair changed or the job
 *   was cancelled.
 */
async function followCompare(s, job, mine) {
  s.following = new AbortController();
  s.result.replaceChildren(workingStrip(job, () => cancelCompare(s, job.id, mine)));
  const ended = await pollJob(job.id, (update) => showProgress(s, mine, update), s.following.signal);
  if (ended === null || mine !== s.token) {
    return false;
  }
  if (ended.state === "cancelled" || ended.result?.cancelled) {
    showCancelled(s);
    return false;
  }
  if (ended.state === "failed") {
    throw new ApiError(409, ended.error_code ?? "unknown", ended.error_params ?? {}, "");
  }
  return true;
}

/**
 * Compare the pair that is picked.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when the verdict is drawn (or the reason it cannot be).
 */
async function change(s) {
  const { ctx } = s;
  const a = Number(s.selectA.value);
  const b = Number(s.selectB.value);
  s.a = a;
  s.b = b;
  keepApart(s);
  const key = `${a}:${b}:${ctx.info().models.map((card) => `${card.number}.${card.measure?.n?.images ?? card.measure?.n ?? 0}`).join(",")}`;
  if (key === s.asked) {
    return;
  }
  s.asked = key;
  const mine = ++s.token;
  s.following?.abort();
  hideCompareGroups(s.groups);
  if (a === b || Number.isNaN(a) || Number.isNaN(b)) {
    s.result.replaceChildren(el("p", { class: "muted", text: t("ui.models.compare.same") }));
    return;
  }
  const unmeasured = [a, b].filter((number) => measureStatus(ctx.info().models.find((card) => card.number === number)?.measure) === "none");
  if (unmeasured.length > 0) {  // no job is queued for a pair that cannot be compared: say what is missing
    s.result.replaceChildren(el("p", { class: "pick-reason", role: "status" }, t("ui.models.compare.not_measured", { count: unmeasured.length, versions: `m${unmeasured[0]}`, first: `m${unmeasured[0]}`, second: `m${unmeasured[1]}` }), " ", reserveLink()));
    return;
  }
  s.result.replaceChildren(workingStrip(null, null));
  await compare(s, mine);
}

/**
 * Ask the verdict of the pair, following the job of a comparison of boxes, and draw it.
 * @param {Object} s - the state of the panel.
 * @param {number} mine - the request number (a newer one wins).
 * @returns {Promise<void>} resolves when the verdict is drawn (or the reason it cannot be).
 */
async function compare(s, mine) {
  const { ctx } = s;
  try {
    const url = `${ctx.base}/models/compare?a=${s.a}&b=${s.b}`;
    let answer = await api(url, { quiet: true });
    if (mine === s.token && answer?.job) {
      answer = (await followCompare(s, answer.job, mine)) ? await api(url, { quiet: true }) : null;
    }
    if (mine === s.token && answer && !answer.job) {
      s.result.replaceChildren(drawVerdict(answer, ctx.families, ctx.info().models, ctx.project.classes, ctx.project.id));
      if (answer.verdict !== "not_enough_data" && !answer.multi_label) {  // nothing to weigh, or sets of classes
        showCompareGroups(s.groups, s.a, s.b, s.asked);
      }
    }
  } catch (error) {
    if (mine === s.token) {
      showFailure(s, error);
    }
  }
}

/**
 * Pick the pair, draw the lists and compare.
 * @param {Object} s - the state of the panel.
 * @param {number} against - the version compared against (A).
 * @param {number} judged - the version judged (B).
 */
function setPair(s, against, judged) {
  s.a = against;
  s.b = judged;
  fill(s);
  change(s);
}

/**
 * Pick the version to compare a version with: the preferred one, or the newest other one, among those that give the
 * same kind of output (separate objects or the class of each pixel, which cannot be compared with each other); with
 * none of the same kind, the newest other one (the panel then says why they cannot be compared).
 * @param {Array<Object>} cards - the version cards, newest first.
 * @param {number|undefined} number - the version to compare.
 * @param {number|null} [preferred] - the version to choose when it can be compared (the current one).
 * @returns {number|null} the number of the other version, or null when there is none.
 */
export function partnerOf(cards, number, preferred = null) {
  const kind = cards.find((card) => card.number === number)?.measure?.output;
  const others = cards.filter((card) => card.number !== number);
  const same = others.filter((card) => card.measure?.output === kind);
  return (same.find((card) => card.number === preferred) ?? same[0] ?? others[0])?.number ?? null;
}

/**
 * Draw the panel again after the versions changed, keeping the pair when both still exist.
 * @param {Object} s - the state of the panel.
 */
function repaint(s) {
  const cards = s.ctx.info().models;
  s.element.hidden = cards.length < 2;
  const numbers = new Set(cards.map((card) => card.number));
  if (!numbers.has(s.a) || !numbers.has(s.b) || s.a === s.b) {
    [s.a, s.b] = [partnerOf(cards, cards[0]?.number), cards[0]?.number ?? null];
  }
  fill(s);
  if (!s.element.hidden) {
    change(s);
  }
}

/**
 * Create the panel.
 * @param {Object} ctx - what the page knows (`base`, `families`, `info`, `project`).
 * @returns {{element: HTMLElement, repaint: Function, setPair: Function}} the panel, a function that draws it again
 *   (the versions changed) and one that picks the pair to compare (and compares).
 */
export function createComparePanel(ctx) {
  const s = createState(ctx);
  repaint(s);
  return { element: s.element, repaint: () => repaint(s), setPair: (against, judged) => setPair(s, against, judged) };
}
