/**
 * Copy the boxes (or the polygons and masks, in a segmentation type) of the previous labeled image onto the image on
 * screen (docs/UX.md 4.1). Images of a fixed camera show the objects nearly where they were in the previous one, so the
 * copy is a starting point to nudge. All of them are copied, or only the ones the person chose (`box-copy-pick.js`:
 * the selected objects, or one class).
 *
 * The copy belongs to the person (`source: "human"`, never a model). It is staged, not saved: it is on screen, selected,
 * and in the history as one step, and nothing is written until the person edits a box, marks the image, or presses
 * Keep. One Undo takes the whole copy back, and leaving the image without keeping it drops it. The control is never
 * offered on an image kept to measure, is off with its reason when no earlier image has boxes (or this one has some),
 * and its shortcut is Shift + D. The texts read through `s.say`, so a segmentation type says shapes, not boxes.
 * @module components/boxes/box-copy
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { keysOf } from "../../shell/key-catalog.js";
import { icon } from "../../shell/icons.js";
import { dismissToastGroups, showToast } from "../../shell/toast.js";
import { hideTip } from "../../shell/tooltip.js";
import { copiedItems } from "./box-copy-items.js";
import { nextBoxId } from "./box-geometry.js";
import { leftMeasure, recount, uncheck } from "./box-marks.js";
import { announce, currentState, paintCurrent, paintSave, paintShapes } from "./box-paint.js";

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
 * Find the image the copy comes from: the nearest earlier image of the list that has boxes, else the last
 * image the person gave boxes on this screen (in To label or To review the earlier images of the list have
 * none).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {{id: string, name: string, boxes: number}|null} the image, or null when there is none.
 */
export function previousSource(s) {
  for (let at = s.queue.index() - 1; at >= 0; at -= 1) {
    const item = s.queue.itemAt(at);
    if (item && (item.boxes ?? 0) > 0 && !isHeldImage(item)) {
      return item;
    }
  }
  const last = s.lastSource;
  return last && last.id !== s.queue.current()?.id ? last : null;
}

/**
 * Remember the image on screen as the copy source of last resort when it has boxes now (and forget it when
 * its last box went). An image kept to measure is never a source.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{id: string, name: string}} image - the image on screen.
 * @param {number} count - how many boxes it has now.
 */
export function noteSource(s, image, count) {
  if (count > 0 && !isHeldImage(image)) {
    s.lastSource = { id: image.id, name: image.name, boxes: count };
  } else if (s.lastSource?.id === image.id) {
    s.lastSource = null;
  }
}

/**
 * Say what the copy control does on the image on screen.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {{hidden: boolean, reason: string|null, source: Object|null}} `hidden` when it is not offered (no image,
 *   an image kept to measure); else `reason`, the sentence that says why it is off (null when
 *   it works), and the image it copies from.
 */
export function copyView(s) {
  const image = s.queue.current();
  if (!image || isHeldImage(image)) {
    return { hidden: true, reason: null, source: null };
  }
  const state = currentState(s);
  const source = previousSource(s);
  if (!state) {
    return { hidden: false, reason: t("ui.loading"), source };
  }
  if (!source) {
    return { hidden: false, reason: s.say("ui.boxes.copy.none"), source };
  }
  return { hidden: false, reason: state.boxes.length > 0 ? s.say("ui.boxes.copy.has_boxes") : null, source };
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
 * Tell whether two images have another shape (width to height), so a copy keeps the place and the share of each
 * object but not its size in pixels.
 * @param {{width?: number, height?: number}} source - the image the objects come from.
 * @param {{width?: number, height?: number}} image - the image on screen.
 * @returns {boolean} true when the ratios differ by more than 2 percent.
 */
function shapesDiffer(source, image) {
  if (!(source.width > 0 && source.height > 0 && image.width > 0 && image.height > 0)) {
    return false;
  }
  return Math.abs((source.width / source.height) / (image.width / image.height) - 1) > 0.02;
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
  const text = s.say("ui.boxes.copy.info", { count, name: s.copies.get(image.id).name });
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
    const name = view.reason ?? s.say("ui.boxes.copy.hint", { count: view.source.boxes, name: view.source.name });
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
    const copy = s.copies.get(image.id);
    const said = s.say("ui.boxes.copy.note", { count: copiedCount(s, image.id), name: copy.name });
    const text = copy.scaled ? `${said} ${s.say("ui.boxes.copy.scaled")}` : said;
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
    ...keysOf("label.copy_previous"),
    description: () => s.say("ui.boxes.keys.copy"),
    handler: () => copyPrevious(s),
  };
}

/**
 * Copy the objects of the previous labeled image onto the image on screen, selected and not saved (the button,
 * Shift + D, and the choice dialog with the objects it picked).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Set<string>|null} [ids=null] - the ids (in the previous image) of the only objects to copy; null copies all.
 * @returns {Promise<void>} resolves when the copy is on screen (or the reason it was not is said).
 */
export async function copyPrevious(s, ids = null) {
  const view = copyView(s);
  const image = s.queue.current();
  if (view.hidden) {
    return;
  }
  if (view.reason !== null) {
    showToast(view.reason, { kind: "info", plain: true, group: COPY_GROUP });
    return;
  }
  let items;
  try {
    const from = await s.session.load(view.source.id);
    items = await copiedItems(s, view.source, from.boxes.filter((item) => s.byId.has(item.class_id) && (ids === null || ids.has(item.id))));
  } catch {
    showToast(s.say("ui.boxes.copy.failed", { name: view.source.name }), { kind: "error", plain: true, group: COPY_GROUP });
    return;
  }
  if (s.signal.aborted || s.queue.current()?.id !== image.id || currentState(s)?.boxes.length) {
    return;  // another image opened, or the person drew while the previous one was read
  }
  stageCopy(s, image, view.source, items);
}

/**
 * Put the objects of a source image on the image on screen as a staged copy of the person.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{id: string}} image - the image on screen.
 * @param {{id: string, name: string}} source - the image the objects come from.
 * @param {Object[]} items - the objects to place, without ids (`copiedItems`).
 */
function stageCopy(s, image, source, items) {
  const state = currentState(s);
  const taken = new Set([...s.session.seen(image.id), ...state.boxes.map((box) => box.id)]);
  const copies = items.map((item) => {
    const id = nextBoxId(taken);
    taken.add(id);
    return { ...item, id };
  });
  if (copies.length === 0) {
    showToast(s.say("ui.boxes.copy.none"), { kind: "info", plain: true, group: COPY_GROUP });
    return;
  }
  const absent = state.absent.filter((classId) => !copies.some((box) => box.class_id === classId));
  s.session.stage(image.id, { ...state, boxes: [...state.boxes, ...copies], absent });
  s.copies.set(image.id, { name: source.name, ids: new Set(copies.map((box) => box.id)), scaled: shapesDiffer(source, image) });
  s.editor.setBoxes(s.session.state(image.id).boxes, s.session.seen(image.id));
  s.editor.select(copies[0].id);
  s.canvas.element.focus({ preventScroll: true });
  hideTip();  // the tooltip of the button spoke of the copy before it was made
  paintSave(s, "pending");
  paintShapes(s);
  paintCurrent(s);
  announce(s, s.say("ui.boxes.copy.note", { count: copies.length, name: source.name }));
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
  s.queue.setBoxes(image.id, { boxes: state.boxes.length, complete: state.complete, status: state.status });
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
  hideTip();  // the tooltip of the button spoke of the copy that is gone
  settlePending(s);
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
  settlePending(s);
}

/**
 * Say Saved again once no copy waits: what is on screen is what was saved before the copy.
 * @param {Object} s - the state of the screen (`createState`).
 */
function settlePending(s) {
  if (s.q("#label-save")?.dataset.state === "pending") {
    paintSave(s, "saved");
  }
}
