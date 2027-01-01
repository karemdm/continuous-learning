/**
 * The Track of the selected box on a frame of a video, in the Shapes tab of the Label screen of boxes. A track names
 * one object across the frames of its video: the person gives the same track to the box of that object on a few frames
 * (the keyframes), then "Fill between keyframes" puts a box on every frame between two keyframes of the same class
 * (`POST .../videos/{video}/tracks/{track}/interpolate`). A filled box is drawn dashed and never teaches a model until
 * a person moves it, resizes it or confirms it as it is. Nothing shows for an image that is not a frame of a video.
 * @module components/boxes/box-track-panel
 */

import { api } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { typePath } from "../../shell/types.js";
import { refreshSummary } from "./box-data.js";
import { reviewSaved } from "./box-marks.js";

/** The value of the option that gives the box a new track. */
const NEW_TRACK = "new";

/**
 * List the tracks a box of a frame can take: the tracks of the video and those of the boxes on screen (not saved yet).
 * @param {Array<{track: number, class_id: string}>} known - the tracks of the video, as the server has them.
 * @param {Object[]} boxes - the boxes on screen.
 * @returns {Array<{track: number, class_id: string}>} one per track, in the order of the numbers.
 */
export function trackChoices(known, boxes) {
  const byTrack = new Map(known.map((item) => [item.track, item.class_id]));
  for (const box of boxes) {
    if (box.track && !byTrack.has(box.track)) {
      byTrack.set(box.track, box.class_id);
    }
  }
  return [...byTrack].sort((a, b) => a[0] - b[0]).map(([track, classId]) => ({ track, class_id: classId }));
}

/**
 * Give the number of a new track: after every track of the video and of the boxes on screen.
 * @param {number} next - the next track the server gave.
 * @param {Object[]} boxes - the boxes on screen.
 * @returns {number} the track.
 */
export function newTrack(next, boxes) {
  return Math.max(next, ...boxes.map((box) => (box.track ?? 0) + 1));
}

/**
 * Say what filling a track did.
 * @param {{filled: number, skipped: number, failed: number}} done - the answer of the server.
 * @returns {string} the sentence of the toast.
 */
export function fillReport(done) {
  const parts = [t("ui.boxes.track.done", { count: done.filled, shown: formatNumber(done.filled) })];
  if (done.skipped > 0) {
    parts.push(t("ui.boxes.track.skipped", { count: done.skipped, shown: formatNumber(done.skipped) }));
  }
  if (done.failed > 0) {
    parts.push(t("ui.boxes.track.failed", { count: done.failed, shown: formatNumber(done.failed) }));
  }
  return parts.join(" ");
}

/**
 * Make the Track of the Shapes tab.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type (boxes).
 * @param {Function} options.nameOf - gives the name of a class id.
 * @param {Function} options.onTrack - called with `(id, track)` when the person gives the box a track (null: none).
 * @param {Function} options.onConfirm - called with the id of a filled box the person confirms as it is.
 * @param {Function} options.onFill - called with a track to fill between its keyframes.
 * @returns {{element: HTMLElement, load: Function, show: Function, busy: Function}} the group: `load(image)` reads the
 *   tracks of the video of the image on screen (again with `load(image, true)`), `show(box, boxes)` fills it for the
 *   selected box (or hides it for none) and `busy(on)` turns its buttons off while a track fills.
 */
export function createTrackPanel({ projectId, type, nameOf, onTrack, onConfirm, onFill }) {
  const s = { base: typePath(projectId, type), nameOf, onTrack, onConfirm, onFill, video: null, known: [], next: 1, box: null, boxes: [], busy: false, reading: 0 };
  s.title = el("span");
  s.note = el("span", { class: "track-note" });  // a filled box says so next to the title
  s.legend = el("legend", { class: "flag-title" }, s.title, s.note);
  s.select = el("select", { class: "input track-select", id: "box-track", onchange: () => chosen(s) });
  s.label = el("label", { class: "track-label", for: "box-track" });
  s.confirm = el("button", { type: "button", class: "btn btn-secondary btn-sm track-confirm", onclick: () => s.box && s.onConfirm(s.box.id) });
  s.fill = el("button", { type: "button", class: "btn btn-secondary btn-sm track-fill", onclick: () => s.box?.track && s.onFill(s.box.track) });
  s.element = el("fieldset", { class: "flag-box track-box", hidden: true }, s.legend, el("div", { class: "track-row" }, s.label, s.select), el("div", { class: "track-actions" }, s.confirm, s.fill));
  return { element: s.element, load: (image, again = false) => load(s, image, again), show: (box, boxes) => show(s, box, boxes), busy: (on) => setBusy(s, on) };
}

/**
 * Read the tracks of the video of the image on screen (once per video, unless asked again).
 * @param {Object} s - the state of the panel.
 * @param {Object|null} image - the image on screen.
 * @param {boolean} again - true to read them even when the video did not change (a fill or a save changed them).
 * @returns {Promise<void>} resolves once they are read.
 */
async function load(s, image, again) {
  const video = image?.video?.id ?? null;
  if (video === s.video && !again) {
    return;
  }
  if (video !== s.video) {
    s.known = [];
    s.next = 1;
  }
  s.video = video;
  s.reading += 1;
  const mine = s.reading;
  if (video === null) {
    paint(s);
    return;
  }
  try {
    const out = await api(`${s.base}/videos/${encodeURIComponent(video)}/tracks`, { quiet: true });
    if (mine === s.reading) {
      s.known = out.tracks;
      s.next = out.next_track;
    }
  } catch {
    // the tracks of the boxes on screen still show; the next image reads them again
  }
  paint(s);
}

/**
 * Fill the group for the selected box.
 * @param {Object} s - the state of the panel.
 * @param {Object|null} box - the selected box (one), or null.
 * @param {Object[]} boxes - every box on screen.
 */
function show(s, box, boxes) {
  s.box = box;
  s.boxes = boxes;
  paint(s);
}

/**
 * Turn the buttons off while a track fills, and back on.
 * @param {Object} s - the state of the panel.
 * @param {boolean} on - true while it fills.
 */
function setBusy(s, on) {
  s.busy = on;
  paint(s);
}

/**
 * Give the selected box the track the person chose.
 * @param {Object} s - the state of the panel.
 */
function chosen(s) {
  if (!s.box) {
    return;
  }
  const value = s.select.value;
  const track = value === "" ? null : value === NEW_TRACK ? newTrack(s.next, s.boxes) : Number(value);
  s.onTrack(s.box.id, track);
}

/**
 * Write the group: the choices of track, the mark of a filled box and the buttons.
 * @param {Object} s - the state of the panel.
 */
function paint(s) {
  const box = s.box;
  s.element.hidden = s.video === null || !box || box.kind !== undefined;  // boxes only, on a frame of a video
  if (s.element.hidden) {
    return;
  }
  s.title.textContent = t("ui.boxes.track.title");
  s.label.textContent = t("ui.boxes.track.label");
  const choices = trackChoices(s.known, s.boxes);
  s.select.replaceChildren(
    el("option", { value: "", text: t("ui.boxes.track.none") }),
    ...choices.map((item) => el("option", { value: String(item.track), text: t("ui.boxes.track.option", { track: item.track, name: s.nameOf(item.class_id) }) })),
    el("option", { value: NEW_TRACK, text: t("ui.boxes.track.new", { track: newTrack(s.next, s.boxes) }) }),
  );
  s.select.value = box.track ? String(box.track) : "";
  s.note.textContent = ` · ${t("ui.boxes.track.filled")}`;
  s.note.hidden = box.interpolated !== true;
  s.confirm.hidden = box.interpolated !== true;
  s.confirm.textContent = t("ui.boxes.track.confirm");
  s.confirm.title = t("ui.boxes.track.filled_note");
  s.fill.hidden = !box.track;
  s.fill.textContent = t("ui.boxes.track.fill");
  s.fill.title = t("ui.boxes.track.fill_hint");
  s.fill.disabled = s.busy;
  s.confirm.disabled = s.busy;
}

/**
 * Fill a track of the video on screen between its keyframes: the edits of the image wait for nothing first (the
 * server fills from the saved keyframes), then the boxes of the other frames are read again on their next visit, the
 * image on screen and the list at once.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {number} track - the track.
 * @returns {Promise<void>} resolves once the track is filled and the screen shows it.
 */
export async function fillTrack(s, track) {
  const image = s.queue.current();
  if (!image?.video) {
    return;
  }
  s.tracks.busy(true);
  try {
    await s.session.flush();
    const done = await api(`${typePath(s.project.id, s.project.type)}/videos/${encodeURIComponent(image.video.id)}/tracks/${track}/interpolate`, { method: "POST" });
    s.session.forget(image.id);
    const fresh = await s.session.latest(image.id);
    if (fresh && s.queue.current()?.id === image.id) {
      reviewSaved(s, image.id, s.session.adopt(image.id, fresh));
    }
    showToast(fillReport(done), { kind: done.failed > 0 ? "error" : "ok" });
    if (s.queue.current()?.id === image.id) {
      await s.queue.reload(s.filter, { id: image.id, index: s.queue.index() });  // the list shows the boxes filled
    }
    s.frames?.reread();
    refreshSummary(s);  // the counts of the header
    await s.tracks.load(image, true);
  } catch {
    // the api helper already said what went wrong
  } finally {
    s.tracks.busy(false);
  }
}
