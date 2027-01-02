/**
 * The Track of the selected box, polygon or mask on a frame of a video, in the Shapes tab of the Label screen. A track
 * names one object across the frames of its video: the person gives the same track to that object on a few frames
 * (the keyframes), then "Fill between keyframes" puts a box on every frame between two keyframes of the same class
 * (`POST .../videos/{video}/tracks/{track}/interpolate`, boxes only), and "Follow" has SAM 2.1 follow the object of
 * a keyframe through the next or the previous frames (`box-track-follow.js`). What they make is drawn dashed and never
 * teaches a model until a person edits it or confirms it as it is. Nothing shows for an image that is not a frame of a
 * video.
 * @module components/boxes/box-track-panel
 */

import { api } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { keysOf } from "../../shell/key-catalog.js";
import { showToast } from "../../shell/toast.js";
import { typePath } from "../../shell/types.js";
import { refreshSummary } from "./box-data.js";
import { reviewSaved } from "./box-marks.js";
import { sameState } from "./box-session.js";

/** The value of the option that gives the box a new track. */
const NEW_TRACK = "new";
/** A follow toward the next frames of the video. */
const FORWARD = "forward";
/** A follow toward the previous frames of the video. */
const BACKWARD = "backward";
/** The frames a follow covers at most, past the frame on screen (the server stops earlier at a keyframe). */
export const FOLLOW_FRAMES = 20;
/** The keys of the track of the selected object: the shortcut, what it says in the `?` list and what it presses. */
const TRACK_KEYS = [
  ["label.track_new", "ui.boxes.keys.track_new", NEW_TRACK],
  ["label.track_fill", "ui.boxes.keys.track_fill", "fill"],
  ["label.follow_back", "ui.boxes.keys.follow_back", BACKWARD],
  ["label.follow_ahead", "ui.boxes.keys.follow_ahead", FORWARD],
];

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
 * Count the keyframes of a track: the frames of the video where the server has it drawn by a person, with the frame
 * on screen counted by what its boxes hold now (not saved yet, perhaps).
 * @param {Array<{track: number, keyframes: number[]}>} known - the tracks of the video, as the server has them.
 * @param {number} track - the track.
 * @param {number|null} frame - the frame number on screen.
 * @param {Object[]} boxes - the boxes on screen.
 * @returns {number} the keyframes.
 */
export function keyframeCount(known, track, frame, boxes) {
  const frames = new Set(known.find((item) => item.track === track)?.keyframes ?? []);
  frames.delete(frame);
  const here = boxes.some((box) => box.track === track && box.interpolated !== true);
  return frames.size + (here ? 1 : 0);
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
 * @param {string} options.type - the annotation type.
 * @param {boolean} [options.shaped=false] - true for polygons and masks: no Fill between keyframes (boxes only).
 * @param {Function} options.nameOf - gives the name of a class id.
 * @param {Function} options.onTrack - called with `(id, track)` when the person gives the box a track (null: none).
 * @param {Function} options.onConfirm - called with the id of a filled box the person confirms as it is.
 * @param {Function} options.onFill - called with a track to fill between its keyframes.
 * @param {Function} options.onFollow - called with `(track, direction)` to follow a track from the frame on screen.
 * @returns {{element: HTMLElement, load: Function, show: Function, busy: Function, progress: Function}} the group:
 *   `load(image)` reads the tracks of the video of the image on screen (again with `load(image, true)`),
 *   `show(box, boxes)` fills it for the selected object (or hides it for none), `busy(on)` turns its buttons off while
 *   a track fills or is followed, and `progress(text, onCancel)` shows how a follow is doing (`progress(null)` hides it).
 */
export function createTrackPanel({ projectId, type, shaped = false, nameOf, onTrack, onConfirm, onFill, onFollow }) {
  const s = { base: typePath(projectId, type), shaped, nameOf, onTrack, onConfirm, onFill, onFollow, video: null, imageId: null, frame: null, known: [], next: 1, box: null, boxes: [], busy: false, reading: 0, onCancel: null };
  s.title = el("span");
  s.note = el("span", { class: "track-note" });  // a filled box says so next to the title
  s.legend = el("legend", { class: "flag-title" }, s.title, s.note);
  s.select = el("select", { class: "input track-select", id: "box-track", onchange: () => chosen(s) });
  s.label = el("label", { class: "track-label", for: "box-track" });
  s.confirm = el("button", { type: "button", class: "btn btn-secondary btn-sm track-confirm", onclick: () => s.box && s.onConfirm(s.box.id) });
  s.fill = el("button", { type: "button", class: "btn btn-secondary btn-sm track-fill", onclick: () => s.box?.track && s.onFill(s.box.track) });
  s.back = el("button", { type: "button", class: "btn btn-secondary btn-sm track-follow", "data-direction": BACKWARD, onclick: () => s.box?.track && s.onFollow(s.box.track, BACKWARD) });
  s.ahead = el("button", { type: "button", class: "btn btn-secondary btn-sm track-follow", "data-direction": FORWARD, onclick: () => s.box?.track && s.onFollow(s.box.track, FORWARD) });
  s.followNote = el("p", { class: "muted track-follow-note", hidden: true });
  s.progressText = el("span", { class: "track-progress-text", role: "status" });
  s.stop = el("button", { type: "button", class: "btn btn-secondary btn-sm track-stop", onclick: () => s.onCancel?.() });
  s.progressRow = el("div", { class: "track-progress", hidden: true }, s.progressText, s.stop);
  s.element = el("fieldset", { class: "flag-box track-box", hidden: true }, s.legend, el("div", { class: "track-row" }, s.label, s.select), el("div", { class: "track-actions" }, s.confirm, s.fill, s.back, s.ahead), s.followNote, s.progressRow);
  return { element: s.element, load: (image, again = false) => load(s, image, again), show: (box, boxes) => show(s, box, boxes), busy: (on) => setBusy(s, on), progress: (text, onCancel) => setProgress(s, text, onCancel), press: (action) => press(s, action) };
}

/**
 * Do from the keyboard what a control of the group does for the selected object: give it a new track, fill its track
 * or follow it. When the control is not there or is off, a toast says why (its title, or that a keyframe of a track
 * must be selected); nothing happens while a fill or a follow runs.
 * @param {Object} s - the state of the panel.
 * @param {string} action - `new`, `fill`, `backward` or `forward`.
 */
function press(s, action) {
  if (s.busy) {
    return;
  }
  if (s.element.hidden) {
    showToast(t("ui.boxes.track.key_needs"), { kind: "info" });
    return;
  }
  if (action === NEW_TRACK) {
    s.select.value = NEW_TRACK;
    chosen(s);
    return;
  }
  const button = { fill: s.fill, [BACKWARD]: s.back, [FORWARD]: s.ahead }[action];
  if (button.hidden || button.disabled) {
    showToast(button.hidden ? t("ui.boxes.track.key_needs") : button.title, { kind: "info" });
    return;
  }
  button.click();
}

/**
 * The shortcuts of the track of the selected object, on a frame of a video only (listed in `?`, remapped in Settings);
 * no Fill for polygons and masks, which fill between keyframes does not place.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts, for `registerScopedHotkeys`.
 */
export function trackKeys(s) {
  return TRACK_KEYS.filter(([, , action]) => action !== "fill" || !s.shaped).map(([id, text, action]) => ({
    ...keysOf(id),
    when: () => Boolean(s.queue.current()?.video),
    description: () => s.say(text),
    handler: () => s.tracks.press(action),
  }));
}

/**
 * Read the tracks of the video of the image on screen, on each frame opened (a track given on the frame before is
 * one to choose on this one, and counts as a keyframe), unless the same frame shows again.
 * @param {Object} s - the state of the panel.
 * @param {Object|null} image - the image on screen.
 * @param {boolean} again - true to read them even on the same frame (a fill or a follow changed them).
 * @returns {Promise<void>} resolves once they are read.
 */
async function load(s, image, again) {
  const video = image?.video?.id ?? null;
  const imageId = image?.id ?? null;
  s.frame = image?.video?.frame ?? null;
  if (video === s.video && imageId === s.imageId && !again) {
    return;
  }
  s.imageId = imageId;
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
 * Show how a follow is doing, with its Cancel, or hide the line.
 * @param {Object} s - the state of the panel.
 * @param {string|null} text - what to say, or null to hide the line.
 * @param {Function} [onCancel] - stops the follow.
 */
function setProgress(s, text, onCancel) {
  s.onCancel = text === null ? null : onCancel ?? null;
  s.progressRow.hidden = text === null;
  s.progressText.textContent = text ?? "";
  s.stop.textContent = t("ui.boxes.track.follow_cancel");
  s.stop.hidden = s.onCancel === null;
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
  s.element.hidden = s.video === null || !box;  // on a frame of a video only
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
  s.fill.hidden = s.shaped || !box.track;  // filling between keyframes places boxes only
  s.fill.textContent = t("ui.boxes.track.fill");
  const lonely = Boolean(box.track) && keyframeCount(s.known, box.track, s.frame, s.boxes) < 2;
  s.fill.title = t(lonely ? "ui.boxes.track.fill_needs" : "ui.boxes.track.fill_hint");
  s.fill.disabled = s.busy || lonely;
  s.confirm.disabled = s.busy;
  paintFollow(s, box);
}

/**
 * Write the buttons that follow the track of a keyframe (an object a person drew, not one made for them), and the line
 * under them that says what they do.
 * @param {Object} s - the state of the panel.
 * @param {Object} box - the selected object.
 */
function paintFollow(s, box) {
  const keyframe = Boolean(box.track) && box.interpolated !== true;
  for (const [button, text] of [[s.back, t("ui.boxes.track.follow_back")], [s.ahead, t("ui.boxes.track.follow_ahead")]]) {
    button.hidden = !keyframe;
    button.disabled = s.busy;
    button.textContent = text;
    button.title = t("ui.boxes.track.follow_hint", { count: FOLLOW_FRAMES, shown: formatNumber(FOLLOW_FRAMES) });
  }
  s.followNote.hidden = !keyframe;
  s.followNote.textContent = t("ui.boxes.track.follow_note");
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
    if (done.frames === 0 && done.failed === 0 && done.skipped === 0) {
      showToast(t("ui.boxes.track.fill_none"), { kind: "warn" });  // nothing changed: the screen and its undo stay
      return;
    }
    showToast(fillReport(done), { kind: done.failed > 0 ? "error" : done.filled === 0 ? "warn" : "ok" });
    await showTrack(s, image);
  } catch {
    // the api helper already said what went wrong
  } finally {
    s.tracks.busy(false);
  }
}

/**
 * Show what the server wrote on the frames of a track: the image on screen is read again, the list, the ruler and the
 * counts of the header at once, and the boxes of the other frames on their next visit.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} image - the frame on screen when the track was filled or followed.
 * @returns {Promise<void>} resolves once the screen shows it.
 */
export async function showTrack(s, image) {
  s.session.forget(image.id);
  const fresh = await s.session.latest(image.id);
  if (fresh && s.queue.current()?.id === image.id) {
    const before = s.session.state(image.id);
    const state = s.session.adopt(image.id, fresh);
    if (!before || !sameState(before, state)) {
      reviewSaved(s, image.id, state);  // the frame on screen changed: its history starts again from it
    }
  }
  if (s.queue.current()?.id === image.id) {
    await s.queue.reload(s.filter, { id: image.id, index: s.queue.index() });  // the list shows the new objects
  }
  s.frames?.reread();
  refreshSummary(s);  // the counts of the header
  await s.tracks.load(image, true);
}
