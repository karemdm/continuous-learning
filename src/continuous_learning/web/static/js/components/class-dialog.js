/**
 * A dialog that asks for one class with the same picker as the Label screen (search included). The Data
 * screen uses it to label a selection and to filter by class. It has the usual visible Close, and picking a
 * class closes it.
 * @module components/class-dialog
 */

import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { readRecent } from "../shell/recent-classes.js";
import { createClassPicker } from "./class-picker.js";

/**
 * Close the dialog and hand the class chosen on.
 * @param {{handle: {close: Function}|null}} s - the dialog being open.
 * @param {Function} onPick - called with the class chosen.
 * @param {{id: string, name: string}} item - the class chosen.
 */
function pickClass(s, onPick, item) {
  s.handle.close();
  onPick(item);
}

/**
 * Ask the person for a class.
 * @param {Object} options - what to show.
 * @param {string} options.projectId - the project (its recent classes are shown first).
 * @param {string} options.title - the (already translated) title.
 * @param {string[]} [options.notes] - lines of text above the picker.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes in project order.
 * @param {Object<string, number>} [options.counts] - images per class id.
 * @param {Function} options.describe - gives the accessible name of a class, `(class, count) => string`.
 * @param {Function} options.onPick - called with the class chosen, after the dialog closed.
 * @returns {{element: HTMLDialogElement, close: Function}} the dialog.
 */
export function openClassDialog({ projectId, title, notes = [], classes, counts = {}, describe, onPick }) {
  const s = { handle: null };
  const picker = createClassPicker({
    classes,
    counts,
    recent: readRecent(projectId),
    numbered: false,
    describe,
    onPick: (item) => pickClass(s, onPick, item),
  });
  const body = el(
    "div",
    { class: "class-dialog" },
    ...notes.map((text) => el("p", { class: "muted", text })),
    picker.element,
  );
  s.handle = openDialog({ title, body, initialFocus: ".picker-input" });
  return s.handle;
}
