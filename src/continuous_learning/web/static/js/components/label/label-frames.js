/**
 * The frame ruler of the Label screens. Under the image of a frame taken from a video: where the frame is in the
 * video (its number and time) and a strip of the frames of that video that are in the list, in the order of the
 * frames, the labeled ones filled and the one on screen marked. A click on the strip opens the frame under it, and
 * `,` and `.` open the previous and the next frame. Nothing shows for an image that is not a frame of a video. A
 * screen may add its own controls at the end of the ruler and mark one frame of the strip (the start of a range of
 * `label-frame-range.js`).
 * @module components/label/label-frames
 */

import { api } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber, videoFrameText } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";

/** The frames one read holds, around the one on screen (the most a page of the images list gives). */
export const FRAMES_MAX = 500;

/** The marks of the strip: past this many frames, neighbouring frames share a mark. */
export const CELLS_MAX = 200;

/**
 * Tell whether an image of the list has its label: a class, or its objects marked complete.
 * @param {Object|null|undefined} image - an image of the images list.
 * @returns {boolean} true when it is labeled.
 */
export function isLabeled(image) {
  return Boolean(image?.label) || image?.status === "complete" || image?.status === "no_object";
}

/**
 * Give the frames of a page of the images list in the order of the frames.
 * @param {Object[]} items - the images (each with its `video`).
 * @returns {Array<{id: string, frame: number, labeled: boolean}>} the frames.
 */
export function framesOf(items) {
  return items
    .filter((image) => image.video)
    .map((image) => ({ id: image.id, frame: image.video.frame, labeled: isLabeled(image) }))
    .sort((a, b) => a.frame - b.frame || (a.id < b.id ? -1 : 1));
}

/**
 * Cut the frames into the marks of the strip, each a run of neighbouring frames.
 * @param {Array<{id: string, labeled: boolean}>} frames - the frames in order.
 * @param {string|null} currentId - the image on screen.
 * @param {number} [most=CELLS_MAX] - the most marks.
 * @param {string|null} [markedId=null] - a frame the screen marks, or null.
 * @returns {Array<{from: number, state: string, current: boolean, marked: boolean}>} per mark: its first frame (a
 *   position in `frames`), `done` (every frame labeled), `some` or `todo`, and whether it holds the image on screen
 *   and the marked frame.
 */
export function frameCells(frames, currentId, most = CELLS_MAX, markedId = null) {
  const count = Math.min(frames.length, most);
  return Array.from({ length: count }, (_, cell) => {
    const from = Math.floor((cell * frames.length) / count);
    const part = frames.slice(from, Math.floor(((cell + 1) * frames.length) / count));
    const done = part.filter((frame) => frame.labeled).length;
    const state = done === part.length ? "done" : done > 0 ? "some" : "todo";
    return { from, state, current: part.some((frame) => frame.id === currentId), marked: part.some((frame) => frame.id === markedId) };
  });
}

/**
 * Give the frame before or after the one on screen.
 * @param {Array<{id: string}>} frames - the frames in order.
 * @param {string|null} currentId - the image on screen.
 * @param {number} step - -1 for the previous frame, 1 for the next.
 * @returns {Object|null} the frame, or null at either end or when the image on screen is not among them.
 */
export function neighbour(frames, currentId, step) {
  const at = frames.findIndex((frame) => frame.id === currentId);
  return at === -1 ? null : (frames[at + step] ?? null);
}

/**
 * Make the frame ruler of a Label screen.
 * @param {Object} queue - the queue of the screen (`createLabelQueue`).
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @returns {{element: HTMLElement, show: Function, active: Function, step: Function, refresh: Function, video: Function,
 *   mark: Function, append: Function, reread: Function}} the ruler: `show(image)` paints it for the image on screen, `active()` tells
 *   whether that image is a frame of a video, `step(-1 | 1)` opens the previous or the next frame, `refresh()` writes
 *   its text in the language now in use, `video()` gives the id of the video on screen (or null), `mark(id)` marks
 *   one frame of the strip (null for none), `append(node)` adds a control at the end of the ruler and `reread()` reads
 *   the frames again (their labels changed).
 */
export function createFrameRuler(queue, signal) {
  const s = { queue, signal, video: null, origin: null, key: null, frames: [], currentId: null, reading: 0, markedId: null };
  s.text = el("p", { class: "frame-ruler-text", id: "label-frames-text" });
  s.track = el("div", { class: "frame-ruler-track", title: t("ui.label.frames.track"), "data-i18n-title": "ui.label.frames.track", "aria-hidden": "true" });
  s.element = el("div", { class: "frame-ruler", id: "label-frames", hidden: true }, s.text, s.track);
  queue.watch((imageId) => {  // a label given or taken away, or a frame that left the list
    if (s.frames.some((frame) => frame.id === imageId)) {
      s.key = markLabeled(s, imageId) ? s.key : null;
      paint(s);
    }
  });
  s.track.addEventListener("click", (event) => {
    const cell = event.target.closest?.(".frame-ruler-cell");
    if (cell) {
      open(s, s.frames[Number(cell.dataset.from)]);
    }
  });
  return {
    element: s.element,
    show: (image) => show(s, image),
    active: () => s.video !== null,
    step: (step) => open(s, neighbour(s.frames, s.currentId, step)),
    refresh: () => paint(s),
    video: () => s.video,
    mark: (id) => markFrame(s, id),
    append: (node) => s.element.append(node),
    reread: () => reread(s),
  };
}

/**
 * Mark one frame of the strip.
 * @param {Object} s - the state of the ruler.
 * @param {string|null} id - the frame, or null for none.
 */
function markFrame(s, id) {
  s.markedId = id;
  paint(s);
}

/**
 * Read the frames of the video on screen again: their labels changed.
 * @param {Object} s - the state of the ruler.
 */
function reread(s) {
  s.key = null;
  show(s, s.queue.current());
}

/**
 * Paint the ruler for the image on screen, and read the frames of its video again when the video or the list changed.
 * @param {Object} s - the state of the ruler.
 * @param {Object|null} image - the image on screen.
 */
function show(s, image) {
  const left = s.currentId;
  s.currentId = image?.id ?? null;
  const video = image?.video?.id ?? null;
  s.element.hidden = video === null;
  if (video !== s.video) {
    s.frames = [];  // the marks of another video never show under this one
  }
  s.video = video;
  if (video === null) {
    return;
  }
  s.origin = image.video;
  if (!markLabeled(s, left)) {  // the label given to the frame just left shows on its mark
    s.key = null;  // or it took the frame out of the list: the frames of the list are read again
  }
  const key = `${video}|${s.queue.path(0, 1)}`;  // the video, the filter and the scope of the list
  if (key !== s.key || !s.frames.some((frame) => frame.id === image.id)) {
    s.key = key;
    read(s, image);
  }
  paint(s);
}

/**
 * Take the labeled state of a frame from the list (it changes while the person labels).
 * @param {Object} s - the state of the ruler.
 * @param {string|null} imageId - the frame.
 * @returns {boolean} false when the frame is on the ruler but left the list (a label took it out of its filter).
 */
function markLabeled(s, imageId) {
  const frame = s.frames.find((item) => item.id === imageId);
  if (!frame) {
    return true;
  }
  const index = s.queue.indexOfId(imageId);
  if (index === -1) {
    return false;
  }
  frame.labeled = isLabeled(s.queue.itemAt(index));
  return true;
}

/**
 * Read the frames of the video of the image on screen that are in the list (the page around that image).
 * @param {Object} s - the state of the ruler.
 * @param {Object} image - the image on screen.
 * @returns {Promise<void>} resolves when the ruler is painted.
 */
async function read(s, image) {
  s.reading += 1;
  const mine = s.reading;
  const path = `${s.queue.path(FRAMES_MAX / 2, FRAMES_MAX, image.id)}&video=${encodeURIComponent(s.video)}`;
  try {
    const data = await api(path, { quiet: true });
    if (mine === s.reading && !s.signal.aborted) {
      s.frames = framesOf(data.items);
      paint(s);
    }
  } catch {
    if (mine === s.reading) {
      s.key = null;  // the next image tries again
    }
  }
}

/**
 * Open a frame of the ruler.
 * @param {Object} s - the state of the ruler.
 * @param {{id: string}|null|undefined} frame - the frame.
 * @returns {Promise<boolean>} true when it moved.
 */
async function open(s, frame) {
  if (!frame || frame.id === s.currentId) {
    return false;
  }
  if (s.queue.indexOfId(frame.id) === -1) {
    s.key = null;  // a frame far in the list: the list is read around it, and the ruler again after it
  }
  return s.queue.openId(frame.id);
}

/**
 * Paint the text and the marks of the ruler.
 * @param {Object} s - the state of the ruler.
 */
function paint(s) {
  const at = s.frames.findIndex((frame) => frame.id === s.currentId);
  const place = at === -1 ? "" : t("ui.label.frames.place", { index: formatNumber(at + 1), total: formatNumber(s.frames.length) });
  s.text.textContent = [videoFrameText(s.origin), place].filter(Boolean).join(" · ");
  s.track.replaceChildren(...frameCells(s.frames, s.currentId, CELLS_MAX, s.markedId).map((cell) => el("span", {
    class: "frame-ruler-cell",
    "data-from": String(cell.from),
    "data-state": cell.state,
    "data-current": cell.current ? "true" : null,
    "data-marked": cell.marked ? "true" : null,
  })));
}
