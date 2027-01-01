/**
 * The "Import a video" dialog: the path of a video on the computer where the app runs, the plan of the frames it
 * takes, and the task they go to.
 *
 * As soon as a video is chosen (typed, pasted or picked with Browse) the server reads it and answers with the plan
 * (`POST .../images/import-video/plan`): how long it is, its frame rate and size, how many images the import makes
 * (one frame per second by default) and a strip of a few frames of that range. "How frames are taken" opens the other
 * choices: one frame every N seconds or every N frames, a start, an end and the most images; each change reads the
 * plan again. "Skip nearly equal frames" (on by default) has the import leave out a frame that looks like the one
 * taken before it; only reading every frame tells how many, so the plan says the import may add fewer and the report
 * of the import counts them. Without the `video` component the dialog offers to install it with the shared install box of the
 * components (`createExtraInstall`), and reads the plan once it is there. Start queues the import job; the page follows it as a folder import.
 * @module components/video-dialog
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { Debounce } from "../shell/debounce.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatClock, formatNumber, videoFrameText } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { createExtraInstall } from "./install-extra.js";
import { createPathPicker } from "./path-picker.js";
import { createTaskFields } from "./task-fields.js";

const STORAGE_KEY = "import_video";  // + ":<project id>": each project remembers its own video
const EXTRA_MISSING = "video_extra_missing";
/** How many frames of the chosen part of the video the plan shows. */
const THUMBS = 6;
/** Milliseconds to wait after the last change of a choice before the plan is read again. */
const REPLAN_DELAY = 400;

/**
 * Write a number of seconds or frames per second with at most two decimals and no trailing zeros.
 * @param {number} value - the number.
 * @returns {string} for example "25", "29.97" or "2.5", written for the language.
 */
function shortNumber(value) {
  return formatNumber(Math.round(value * 100) / 100);
}

/**
 * Make a labelled number field of the advanced choices.
 * @param {string} id - the id of the field.
 * @param {string} label - the key of its label.
 * @param {Object} [attributes={}] - more attributes (`value`, `min`, `step`, `placeholder`).
 * @returns {{field: HTMLElement, input: HTMLInputElement}} the field (label and input) and the input.
 */
function numberField(id, label, attributes = {}) {
  const input = el("input", { class: "input", id, type: "number", inputmode: "decimal", min: "0", ...attributes });
  return { input, field: el("div", { class: "field" }, el("label", { class: "field-label", for: id, text: t(label) }), input) };
}

/**
 * Make a choice of how the step is counted (seconds or frames).
 * @param {string} value - "seconds" or "frames".
 * @param {string} label - the key of its text.
 * @param {boolean} checked - chosen at first.
 * @returns {{label: HTMLElement, input: HTMLInputElement}} the row and its radio.
 */
function stepChoice(value, label, checked) {
  const input = el("input", { type: "radio", name: "video-step-kind", id: `video-by-${value}`, value });
  input.checked = checked;
  return { input, label: el("label", { class: "check", for: `video-by-${value}` }, input, el("span", { text: t(label) })) };
}

/**
 * Build the elements of the dialog.
 * @param {string} projectId - the project that receives the images.
 * @returns {Object} the elements: `input`, `error`, `reading`, `plan`, `facts`, `count`, `capped`, `strip`,
 *   `similar`, `similarHint`, `bySeconds`, `byFrames`, `step`, `start`, `end`, `most`, `advanced`, `extra`.
 */
function buildParts(projectId) {
  const input = el("input", {
    class: "input",
    id: "video-path",
    type: "text",
    autocomplete: "off",
    spellcheck: "false",
    autocapitalize: "off",
    placeholder: t("ui.data.video.placeholder"),
    value: readSetting(`${STORAGE_KEY}:${projectId}`, ""),
    "aria-describedby": "video-help video-error",
  });
  const bySeconds = stepChoice("seconds", "ui.data.video.by_seconds", true);
  const byFrames = stepChoice("frames", "ui.data.video.by_frames", false);
  const step = numberField("video-step", "ui.data.video.step", { min: "0", step: "any" });
  const start = numberField("video-start", "ui.data.video.start", { value: "0", step: "any" });
  const end = numberField("video-end", "ui.data.video.end", { step: "any", placeholder: t("ui.data.video.end_placeholder") });
  const most = numberField("video-most", "ui.data.video.max", { min: "1", step: "1", inputmode: "numeric" });
  const parts = {
    input,
    bySeconds: bySeconds.input,
    byFrames: byFrames.input,
    step: step.input,
    start: start.input,
    end: end.input,
    most: most.input,
    error: el("p", { class: "field-error", id: "video-error", role: "alert" }),
    reading: el("p", { class: "muted", id: "video-reading", role: "status" }),
    facts: el("p", { class: "muted", id: "video-facts" }),
    count: el("p", { class: "video-count", id: "video-count" }),
    capped: el("p", { class: "muted", id: "video-capped" }),
    strip: el("ul", { class: "video-strip", id: "video-strip", "aria-label": t("ui.data.video.thumbs") }),
    similar: el("input", { type: "checkbox", id: "video-similar", "aria-describedby": "video-similar-hint" }),
    similarHint: el("p", { class: "muted", id: "video-similar-hint", text: t("ui.data.video.similar_hint") }),
  };
  parts.similar.checked = true;  // nearly equal frames are skipped unless the person clears the box
  const similarRow = el("label", { class: "check", for: "video-similar" }, parts.similar, el("span", { text: t("ui.data.video.similar") }));
  parts.advanced = el(
    "details",
    { class: "video-advanced" },
    el("summary", { text: t("ui.data.video.advanced") }),
    el("div", { class: "video-choices" }, el("div", { class: "video-kinds", role: "radiogroup" }, bySeconds.label, byFrames.label), step.field, start.field, end.field, most.field),
  );
  parts.plan = el("section", { class: "video-plan", id: "video-plan", hidden: true }, parts.facts, parts.count, parts.capped, parts.strip, similarRow, parts.similarHint);
  parts.extra = el("div", { class: "video-extra", id: "video-extra", hidden: true }, el("p", { text: t("ui.data.video.extra") }));
  return parts;
}

/**
 * Read the choices of the plan from the fields. A step or a most left empty is not sent, so the server's default
 * applies; the answer of the first plan fills them (`showPlan`).
 * @param {Object} parts - the elements of the dialog.
 * @returns {Object|null} the body of a plan or an import (without the task), or null when a number is not valid
 *   (the field says so).
 */
export function readChoices(parts) {
  const path = parts.input.value.trim();
  const stepText = parts.step.value.trim();
  const mostText = parts.most.value.trim();
  const values = { step: Number(stepText), start: Number(parts.start.value || 0), most: Number(mostText) };
  const endText = parts.end.value.trim();
  const end = endText === "" ? null : Number(endText);
  const bad = [
    [parts.step, stepWrong(stepText, values.step, parts.byFrames.checked)],
    [parts.start, !(values.start >= 0)],
    [parts.end, end !== null && !(end > 0)],
    [parts.most, mostText !== "" && (!(values.most >= 1) || !Number.isInteger(values.most))],
  ];
  for (const [input, wrong] of bad) {
    if (wrong) {
      input.setAttribute("aria-invalid", "true");
    } else {
      input.removeAttribute("aria-invalid");
    }
  }
  if (bad.some(([, wrong]) => wrong)) {
    parts.error.textContent = t("ui.data.video.invalid");
    return null;
  }
  const body = { path, start: values.start, end, skip_similar: parts.similar.checked, ...(mostText === "" ? {} : { max_frames: values.most }) };
  if (parts.byFrames.checked) {
    return { ...body, every_frames: values.step };
  }
  return stepText === "" ? body : { ...body, every_seconds: values.step };
}

/**
 * Tell whether the step field holds a wrong number: a step by seconds may be empty (the server's default
 * applies), a step by frames may not.
 * @param {string} text - the text of the field.
 * @param {number} value - the number it reads as.
 * @param {boolean} byFrames - the step counts frames.
 * @returns {boolean} true when the step is wrong.
 */
function stepWrong(text, value, byFrames) {
  if (text === "") {
    return byFrames;
  }
  return !(value > 0) || (byFrames && !Number.isInteger(value));
}

/**
 * Say how many images the plan makes, in the words of its step.
 * @param {Object} plan - the `plan` of the answer.
 * @returns {string} for example "1 frame per second: about 12 images".
 */
export function countText(plan) {
  const count = plan.count;
  if (plan.every_frames !== null && plan.every_frames !== undefined) {
    return t("ui.data.video.per_frames", { frames: formatNumber(plan.every_frames), count });
  }
  if (plan.every_seconds === 1) {
    return t("ui.data.video.per_second", { count });
  }
  return t("ui.data.video.per_seconds", { seconds: shortNumber(plan.every_seconds), count });
}

/**
 * Make one picture of the strip, with the frame and the time under it.
 * @param {{frame: number, time: number, image: string}} thumb - a thumbnail of the answer.
 * @returns {HTMLElement} the list item.
 */
function thumbItem(thumb) {
  const caption = videoFrameText(thumb);
  return el("li", { class: "video-thumb" }, el("img", { src: thumb.image, alt: caption, loading: "lazy" }), el("span", { class: "muted", text: caption }));
}

/**
 * Show the plan the server answered.
 * @param {Object} parts - the elements of the dialog.
 * @param {{video: Object, plan: Object, thumbs: Object[]}} answer - the answer.
 */
export function showPlan(parts, answer) {
  const { video, plan, thumbs } = answer;
  parts.facts.textContent = t("ui.data.video.facts", {
    duration: formatClock(video.duration),
    fps: shortNumber(video.fps),
    width: formatNumber(video.width),
    height: formatNumber(video.height),
  });
  parts.count.textContent = countText(plan);
  parts.capped.textContent = plan.capped ? t("ui.data.video.capped", { count: plan.count }) : "";
  parts.capped.hidden = !plan.capped;
  parts.strip.replaceChildren(...(thumbs ?? []).map(thumbItem));
  parts.strip.hidden = !thumbs?.length;
  if (parts.most.value === "") {
    parts.most.value = String(plan.max_frames);
  }
  if (parts.step.value === "" && !parts.byFrames.checked) {
    parts.step.value = String(plan.every_seconds);
  }
  parts.end.placeholder = `${t("ui.data.video.end_placeholder")} (${shortNumber(video.duration)})`;
  parts.plan.hidden = false;
}

/**
 * Turn the Start button off while the `video` component is missing (nothing could start), and back on once it is.
 * @param {Object} s - the state of the dialog (`dialog`).
 * @param {boolean} missing - the component is not installed.
 */
function markStartable(s, missing) {
  const start = s.dialog?.element.querySelector(".dialog-foot .btn-primary");
  if (start) {
    start.disabled = missing;
  }
}

/**
 * Write a refusal of the server under the path, or offer the `video` component when it is missing (its install box
 * is made the first time).
 * @param {Object} s - the state of the dialog (`parts`, `signal`, `installBox`).
 * @param {ApiError} failure - the refusal.
 */
function showRefusal(s, failure) {
  const { parts } = s;
  parts.plan.hidden = true;
  if (failure.code === EXTRA_MISSING) {
    if (!s.installBox) {
      s.installBox = createExtraInstall({ extra: "video", signal: s.signal, onInstalled: () => videoInstalled(s) });
      parts.extra.append(s.installBox);
    }
    parts.extra.hidden = false;
    markStartable(s, true);
    return;
  }
  parts.error.textContent = errorText(failure);
  parts.input.setAttribute("aria-invalid", "true");
}

/**
 * Read the plan of the video and the choices, and show it; an answer that a newer reading overtook is dropped.
 * @param {Object} s - the state of the dialog (`projectId`, `parts`, `token`).
 * @returns {Promise<void>} resolves when shown.
 */
export async function readPlan(s) {
  const { parts } = s;
  parts.error.textContent = "";
  parts.input.removeAttribute("aria-invalid");
  const body = readChoices(parts);
  if (body === null || body.path === "") {
    return;
  }
  const mine = ++s.token;
  parts.reading.textContent = t("ui.data.video.reading");
  try {
    const answer = await api(`/api/projects/${s.projectId}/images/import-video/plan`, { method: "POST", body: { ...body, thumbs: THUMBS }, quiet: true });
    if (mine === s.token) {
      parts.extra.hidden = true;
      markStartable(s, false);
      showPlan(parts, answer);
    }
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    if (mine === s.token) {
      showRefusal(s, failure);
    }
  } finally {
    if (mine === s.token) {
      parts.reading.textContent = "";
    }
  }
}

/**
 * Hide the offer once the `video` component is installed, then read the plan.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<void>} resolves when the plan was read.
 */
function videoInstalled(s) {
  s.parts.extra.hidden = true;
  markStartable(s, false);
  return readPlan(s);
}

/**
 * Queue the import of the frames of the video into a new task.
 * @param {Object} s - the state of the dialog (`projectId`, `parts`, `fields`, `onStarted`).
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when something must be fixed first.
 */
export async function startImport(s) {
  const { parts, fields } = s;
  parts.error.textContent = "";
  const body = readChoices(parts);
  if (body === null) {
    return false;
  }
  if (body.path === "") {
    parts.error.textContent = t("ui.data.video.empty");
    parts.input.setAttribute("aria-invalid", "true");
    parts.input.focus();
    return false;
  }
  if (!fields.validate()) {
    return false;
  }
  try {
    const job = await api(`/api/projects/${s.projectId}/images/import-video`, { method: "POST", body: { ...body, ...fields.values() }, quiet: true });
    fields.remember();
    writeSetting(`${STORAGE_KEY}:${s.projectId}`, body.path);
    window.setTimeout(() => s.onStarted(job), 0);
    return undefined;
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    if (!fields.showError(failure, errorText(failure))) {
      showRefusal(s, failure);
      if (failure.code === EXTRA_MISSING) {  // the button was pressed before the plan said so: say why nothing started
        parts.error.textContent = t("ui.data.video.extra_first");
        parts.input.focus();
      }
    }
    return false;
  }
}

/**
 * Read the plan again a moment after the last change of a choice.
 * @param {Object} s - the state of the dialog.
 */
function bindChoices(s) {
  const { parts } = s;
  const later = new Debounce(() => readPlan(s), REPLAN_DELAY);
  for (const input of [parts.bySeconds, parts.byFrames, parts.step, parts.start, parts.end, parts.most]) {
    input.addEventListener("input", () => later.run());
    input.addEventListener("change", () => later.run());
  }
  parts.input.addEventListener("input", () => {  // a path being fixed is no longer the one the message was about
    parts.error.textContent = "";
    parts.input.removeAttribute("aria-invalid");
  });
  parts.input.addEventListener("change", () => readPlan(s));
  parts.similar.addEventListener("change", () => {  // the count of the plan is the same: only the hint changes
    parts.similarHint.hidden = !parts.similar.checked;
  });
  s.signal.addEventListener("abort", () => later.cancel(), { once: true });
}

/**
 * Open the dialog.
 * @param {string} projectId - the project that receives the images.
 * @param {Array<{name: string}>} tasks - the tasks of the project (for the suggested name and the name check).
 * @param {Function} onStarted - called with the queued job (as the API gave it) after the dialog closed.
 * @returns {Object} the state of the dialog (`parts`, `dialog`).
 */
export function videoDialog(projectId, tasks, onStarted) {
  const parts = buildParts(projectId);
  const fields = createTaskFields({ projectId, tasks, idPrefix: "video-task" });
  const picker = createPathPicker({ input: parts.input, id: "video-picker", mode: "videos" });
  const closed = new AbortController();
  const s = { projectId, parts, fields, onStarted, token: 0, signal: closed.signal, dialog: null, installBox: null };
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.data.video.intro") }),
    el("div", { class: "field" }, el("label", { class: "field-label", for: "video-path", text: t("ui.data.video.label") }), picker.row, parts.error, parts.reading),
    el("p", { class: "muted", id: "video-help", text: t("ui.data.video.help") }),
    parts.extra,
    parts.plan,
    parts.advanced,
    fields.element,
  );
  bindChoices(s);
  s.dialog = openDialog({
    title: t("ui.data.video.title"),
    body,
    initialFocus: "#video-path",
    onClose: () => closed.abort(),
    actions: [{ label: t("ui.data.video.go"), kind: "primary", onClick: () => startImport(s) }],
  });
  s.dialog.element.classList.add("dialog-wide");
  if (parts.input.value.trim() !== "") {
    readPlan(s);  // the video of the last import of this project: its plan at once
  }
  return s;
}
