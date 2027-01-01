/**
 * The class for a range of frames, on the frame ruler of the Label screen of classes. "Start a range here" marks the
 * frame on screen as one end; the person then opens another frame of the same video (a click on the strip, or `,` and
 * `.`) that has a class, and "Give {class} to frames a–b" asks, then gives that class to every frame of the video
 * between the two, both included (`POST .../labels/frame-range`). Only frames without a label take it: a frame that
 * already has one keeps it, and a frame kept to measure stays out, so the measure never changes. The start goes when
 * the range is given, when the person cancels it (the same button on the start frame) or when another video opens.
 * @module components/label/label-frame-range
 */

import { api } from "../../shell/api.js";
import { askDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { typePath } from "../../shell/types.js";

/**
 * Give the class of a frame a range can give: its only class.
 * @param {Object|null} image - the image on screen.
 * @returns {string|null} the class id, or null when it has none or several.
 */
export function rangeClass(image) {
  const label = image?.label ?? null;
  if (!label || (label.classes ?? []).length > 1) {
    return null;
  }
  return label.class_id ?? label.classes?.[0] ?? null;
}

/**
 * Give both ends of a range in the order of the video.
 * @param {{frame: number}} start - the start of the range (a frame number).
 * @param {{frame: number}} end - the frame on screen.
 * @returns {{from: number, to: number}} the first and the last frame numbers.
 */
export function rangeEnds(start, end) {
  return { from: Math.min(start.frame, end.frame), to: Math.max(start.frame, end.frame) };
}

/**
 * Say what a range did.
 * @param {{updated: string[], failed: Object[], measure: number, labeled: number}} done - the answer of the server.
 * @param {string} name - the name of the class.
 * @returns {string} the sentence of the toast.
 */
export function rangeReport(done, name) {
  const parts = [t("ui.label.range.done", { name, count: done.updated.length, shown: formatNumber(done.updated.length) })];
  const kept = done.labeled + done.measure;
  if (kept > 0) {
    parts.push(t("ui.label.range.kept", { count: kept, shown: formatNumber(kept) }));
  }
  if (done.failed.length > 0) {
    parts.push(t("ui.label.range.failed", { count: done.failed.length, shown: formatNumber(done.failed.length) }));
  }
  return parts.join(" ");
}

/**
 * Add the class for a range of frames to a frame ruler.
 * @param {Object} options - how it works.
 * @param {Object} options.ruler - the frame ruler (`createFrameRuler`).
 * @param {Object} options.queue - the list of images; a label given to the frame on screen paints the buttons again.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type (its label is the class of the whole image).
 * @param {Function} options.nameOf - gives the name of a class id.
 * @param {Function} options.onDone - called once a range is given (the list reads the labels again).
 * @returns {{show: Function, refresh: Function}} `show(image)` paints the buttons for the image on screen and
 *   `refresh()` writes them in the language now in use.
 */
export function createFrameRange({ ruler, queue, projectId, type, nameOf, onDone }) {
  const s = { ruler, projectId, type, nameOf, onDone, start: null, image: null, video: null, busy: false };
  s.startButton = el("button", { type: "button", class: "btn btn-ghost btn-sm frame-range-start", onclick: () => toggleStart(s) });
  s.applyButton = el("button", { type: "button", class: "btn btn-secondary btn-sm frame-range-apply", hidden: true, onclick: () => apply(s) });
  s.element = el("span", { class: "frame-range" }, s.startButton, s.applyButton);
  ruler.append(s.element);
  queue.watch((imageId) => {  // the frame on screen got or lost its class without another frame opening (the end of the list)
    if (imageId === s.image?.id && queue.current()?.id === imageId) {
      s.image = queue.current();
      paint(s);
    }
  });
  return { show: (image) => show(s, image), refresh: () => paint(s) };
}

/**
 * Paint the buttons for the image on screen, and drop the start when another video opened.
 * @param {Object} s - the state of the range.
 * @param {Object|null} image - the image on screen.
 */
function show(s, image) {
  s.image = image;
  const video = image?.video?.id ?? null;
  if (video !== s.video) {
    s.video = video;
    setStart(s, null);
  }
  paint(s);
}

/**
 * Set the start of the range (or none) and mark it on the strip.
 * @param {Object} s - the state of the range.
 * @param {{id: string, frame: number}|null} start - the start.
 */
function setStart(s, start) {
  s.start = start;
  s.ruler.mark(start?.id ?? null);
}

/**
 * Start the range on the frame on screen, or cancel it when the frame on screen is its start.
 * @param {Object} s - the state of the range.
 */
function toggleStart(s) {
  const image = s.image;
  if (!image?.video) {
    return;
  }
  setStart(s, s.start?.id === image.id ? null : { id: image.id, frame: image.video.frame });
  paint(s);
}

/**
 * Write the buttons: the start (start, move or cancel) and, from another frame with a class, the range to give.
 * @param {Object} s - the state of the range.
 */
function paint(s) {
  const image = s.image;
  s.element.hidden = !image?.video;
  if (!image?.video) {
    return;
  }
  const here = s.start?.id === image.id;
  s.startButton.textContent = t(here ? "ui.label.range.cancel" : s.start ? "ui.label.range.move" : "ui.label.range.start");
  s.startButton.setAttribute("aria-pressed", here ? "true" : "false");
  const classId = rangeClass(image);
  s.applyButton.hidden = !s.start || here || classId === null;
  if (!s.applyButton.hidden) {
    const { from, to } = rangeEnds(s.start, image.video);
    s.applyButton.textContent = t("ui.label.range.apply", { name: s.nameOf(classId), from: formatNumber(from), to: formatNumber(to) });
  }
  s.applyButton.disabled = s.busy;
}

/**
 * Ask, then give the class of the frame on screen to the frames from the start to it.
 * @param {Object} s - the state of the range.
 * @returns {Promise<void>} resolves once the range is given or the person said no.
 */
async function apply(s) {
  const image = s.image;
  const classId = rangeClass(image);
  if (!s.start || !image?.video || classId === null || s.busy) {
    return;
  }
  const name = s.nameOf(classId);
  const { from, to } = rangeEnds(s.start, image.video);
  const yes = await askDialog({
    title: t("ui.label.range.title", { name }),
    body: el("p", { text: t("ui.label.range.body", { name, from: formatNumber(from), to: formatNumber(to) }) }),
    action: { label: t("ui.label.range.action", { name }), kind: "primary" },
  });
  if (!yes) {
    return;
  }
  s.busy = true;
  paint(s);
  try {
    const body = { video: image.video.id, first: s.start.id, last: image.id, class_id: classId };
    const done = await api(`${typePath(s.projectId, s.type)}/labels/frame-range`, { method: "POST", body });
    setStart(s, null);
    showToast(rangeReport(done, name), { kind: "ok" });
    s.onDone();
  } catch {
    // the api helper already said what went wrong; the start stays, so the person can try again
  } finally {
    s.busy = false;
    paint(s);
  }
}
