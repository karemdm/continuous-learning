/**
 * Copy the boxes of the previous labeled image onto the image on screen (docs/UX.md 4.1). Images of a fixed camera
 * show the objects nearly where they were in the previous one, so the copy is a starting point to nudge.
 *
 * The copy belongs to the person (`source: "human"`, never a model). It is staged, not saved: it is on screen, selected,
 * and in the history as one step, and nothing is written until the person edits a box, marks the image, or presses
 * Keep. One Undo takes the whole copy back, and leaving the image without keeping it drops it. The control is never
 * offered on an image kept to measure, is off with its reason when no earlier image has boxes (or this one has some),
 * and its shortcut is Shift + D.
 * @module components/boxes/box-copy
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { dismissToastGroups, showToast } from "../../shell/toast.js";
import { nextBoxId } from "./box-geometry.js";
import { leftMeasure, recount, uncheck } from "./box-marks.js";
import { announce, currentState, paintCurrent, paintShapes } from "./box-paint.js";

const COPY_GROUP = "box-copy";  // the toasts of the copy replace each other
const NOTE_KIND = "copy";  // `data-kind` of the line under the strip that says the copy is not saved yet

/**
 * Tell whether an image is kept to measure (its answer is hidden until it is labeled): it never takes a copy.
 * @param {{reference?: {seen: boolean}}|null|undefined} image - an image of the queue.
 * @returns {boolean} true when it is kept to measure.
 */
export function isHeldImage(image) {
  return Boolean(image?.reference && !image.reference.seen);
}

/**
 * Find the image the copy comes from: the nearest earlier image of the list that has boxes.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {{id: string, name: string, boxes: number}|null} the image, or null when no earlier one has boxes.
 */
export function previousSource(s) {
  for (let at = s.queue.index() - 1; at >= 0; at -= 1) {
    const item = s.queue.itemAt(at);
    if (item && (item.boxes ?? 0) > 0 && !isHeldImage(item)) {
      return item;
    }
  }
  return null;
}

/**
 * Say what the copy control does on the image on screen.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {{hidden: boolean, reason: string|null, source: Object|null}} `hidden` when it is not offered (no image,
 *   an image kept to measure, polygons and masks); else `reason`, the sentence that says why it is off (null when
 *   it works), and the image it copies from.
 */
export function copyView(s) {
  const image = s.queue.current();
  if (s.shaped || !image || isHeldImage(image)) {
    return { hidden: true, reason: null, source: null };
  }
  const state = currentState(s);
  const source = previousSource(s);
  if (!state) {
    return { hidden: false, reason: t("ui.loading"), source };
  }
  if (!source) {
    return { hidden: false, reason: t("ui.boxes.copy.none"), source };
  }
  return { hidden: false, reason: state.boxes.length > 0 ? t("ui.boxes.copy.has_boxes") : null, source };
}

/**
 * Build the button of the bottom bar (its texts are written by `paintCopy`).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {HTMLElement} the button.
 */
export function buildCopyButton(s) {
  s.copyButton = el("button", { type: "button", class: "btn btn-secondary", id: "label-copy", hidden: true, "aria-disabled": "true", onclick: () => copyPrevious(s) }, icon("copy"), el("span"));
  return s.copyButton;
}

/**
 * Count the boxes of an image that came from its copy and are still there.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 * @returns {number} how many.
 */
function copiedCount(s, imageId) {
  const copy = s.copies.get(imageId);
  return copy ? (s.session.state(imageId)?.boxes ?? []).filter((box) => copy.ids.has(box.id)).length : 0;
}

/**
 * Write the text of the Info tab row: how many boxes came from which image, and that they are not saved yet.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{id: string}} image - the image on screen.
 * @returns {string|undefined} the sentence, or undefined when the image has no copied box.
 */
export function copiedText(s, image) {
  const count = copiedCount(s, image.id);
  if (count === 0) {
    return undefined;
  }
  const text = t("ui.boxes.copy.info", { count, name: s.copies.get(image.id).name });
  return s.session.isStaged(image.id) ? `${text} ${t("ui.boxes.copy.pending")}` : text;
}

/**
 * Draw the button (its name, its reason when it is off) and the line that says a copy is not saved yet.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintCopy(s) {
  if (s.copyButton === null) {
    return;  // the bar is not built yet
  }
  const view = copyView(s);
  const button = s.copyButton;
  button.hidden = view.hidden;
  if (!view.hidden) {
    const label = t("ui.boxes.copy.label");
    const name = view.reason ?? t("ui.boxes.copy.hint", { count: view.source.boxes, name: view.source.name });
    button.setAttribute("aria-disabled", String(view.reason !== null));
    button.title = name;
    button.setAttribute("aria-label", view.reason ? `${label}. ${view.reason}` : `${label}. ${name}`);
    button.querySelector("span").textContent = label;
  }
  paintCopyNote(s);
}

/**
 * Show the line under the strip while the copy of the image on screen waits (Keep saves it), and take it away after.
 * @param {Object} s - the state of the screen (`createState`).
 */
function paintCopyNote(s) {
  const image = s.queue.current();
  const note = s.q("#label-note");
  if (image && s.copies.has(image.id) && s.session.isStaged(image.id)) {
    const text = t("ui.boxes.copy.note", { count: copiedCount(s, image.id), name: s.copies.get(image.id).name });
    if (note.dataset.kind === NOTE_KIND && note.firstChild?.textContent === text) {
      return;  // already drawn: the focus on Keep stays
    }
    note.hidden = false;
    note.dataset.kind = NOTE_KIND;
    note.replaceChildren(el("span", { text }), el("button", { type: "button", class: "btn btn-secondary", text: t("ui.boxes.copy.keep"), onclick: () => confirmCopy(s) }));
  } else if (note.dataset.kind === NOTE_KIND) {
    note.hidden = true;
    delete note.dataset.kind;
    note.replaceChildren();
  }
}

/**
 * The shortcut of the copy, listed in the `?` dialog (Shift + D; a plain D is not taken, and no key fires in a text field).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object} the shortcut, for `registerScopedHotkeys`.
 */
export function copyKey(s) {
  return {
    match: (event) => event.code === "KeyD" && event.shiftKey,
    label: "Shift + D",
    description: () => t("ui.boxes.keys.copy"),
    handler: () => copyPrevious(s),
  };
}

/**
 * Copy the boxes of the previous labeled image onto the image on screen, selected and not saved (the button, Shift + D).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Promise<void>} resolves when the copy is on screen (or the reason it was not is said).
 */
export async function copyPrevious(s) {
  const view = copyView(s);
  const image = s.queue.current();
  if (view.hidden) {
    return;
  }
  if (view.reason !== null) {
    showToast(view.reason, { kind: "info", plain: true, group: COPY_GROUP });
    return;
  }
  let from;
  try {
    from = await s.session.load(view.source.id);
  } catch {
    showToast(t("ui.boxes.copy.failed", { name: view.source.name }), { kind: "error", plain: true, group: COPY_GROUP });
    return;
  }
  if (s.signal.aborted || s.queue.current()?.id !== image.id || currentState(s)?.boxes.length) {
    return;  // another image opened, or the person drew while the previous one was read
  }
  stageCopy(s, image, view.source, from);
}

/**
 * Put the boxes of a source image on the image on screen as a staged copy of the person.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{id: string}} image - the image on screen.
 * @param {{id: string, name: string}} source - the image the boxes come from.
 * @param {{boxes: Object[]}} from - the state of the source image.
 */
function stageCopy(s, image, source, from) {
  const state = currentState(s);
  const taken = new Set([...s.session.seen(image.id), ...state.boxes.map((box) => box.id)]);
  const copies = [];
  for (const box of from.boxes.filter((item) => s.byId.has(item.class_id))) {
    const id = nextBoxId(taken);
    taken.add(id);
    copies.push({ id, class_id: box.class_id, bbox: [...box.bbox], source: "human" });  // the person's, whoever drew the original
  }
  if (copies.length === 0) {
    showToast(t("ui.boxes.copy.none"), { kind: "info", plain: true, group: COPY_GROUP });
    return;
  }
  const absent = state.absent.filter((classId) => !copies.some((box) => box.class_id === classId));
  s.session.stage(image.id, { ...state, boxes: [...state.boxes, ...copies], absent });
  s.copies.set(image.id, { name: source.name, ids: new Set(copies.map((box) => box.id)) });
  s.editor.setBoxes(s.session.state(image.id).boxes, s.session.seen(image.id));
  s.editor.select(copies[0].id);
  s.canvas.element.focus({ preventScroll: true });
  paintShapes(s);
  paintCurrent(s);
  announce(s, t("ui.boxes.copy.note", { count: copies.length, name: source.name }));
}

/**
 * Let the copy count as the person's work: the counters follow and the save goes ahead. An edit of a box, a mark on
 * the image and Keep all come here first.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {boolean} true when a copy was waiting.
 */
export function keepCopy(s) {
  const image = s.queue.current();
  if (!image || !s.session.isStaged(image.id)) {
    return false;
  }
  const state = s.session.state(image.id);
  const copy = s.copies.get(image.id);
  recount(s, { ...state, boxes: state.boxes.filter((box) => !copy?.ids.has(box.id)) }, state);
  uncheck(s, image.id);
  s.session.keep(image.id);
  s.queue.setBoxes(image.id, { boxes: state.boxes.length, complete: state.complete });
  leftMeasure(s, image.id, state.boxes.length);
  return true;
}

/**
 * Keep the copy as it is (the Keep button).
 * @param {Object} s - the state of the screen (`createState`).
 */
export function confirmCopy(s) {
  if (keepCopy(s)) {
    paintShapes(s);
    paintCurrent(s);
    announce(s, t("ui.boxes.copy.kept"));
  }
}

/**
 * Take the whole copy back in one step (Undo while it waits), and say so.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {boolean} true when a copy was waiting and is gone.
 */
export function undoCopy(s) {
  const image = s.queue.current();
  const state = image ? s.session.discard(image.id) : null;
  if (state === null) {
    return false;
  }
  s.copies.delete(image.id);
  s.editor.setBoxes(state.boxes, s.session.seen(image.id));
  paintShapes(s);
  paintCurrent(s);
  announce(s, t("ui.label.undo.done"));
  return true;
}

/**
 * Drop the copies that were never kept when another image opens: nothing of them was saved.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string|null} openId - the image that opens (its own copy stays).
 */
export function dropPendingCopies(s, openId) {
  dismissToastGroups([COPY_GROUP]);  // what was said about the copy of the previous image is not about this one
  for (const id of [...s.copies.keys()]) {
    if (id !== openId && s.session.isStaged(id)) {
      s.session.discard(id);
      s.copies.delete(id);
    }
  }
}
