/**
 * Copy only some of the objects of the previous labeled image (docs/UX.md 4.1): the button "Copy some" next to
 * "Copy previous" opens a dialog that lists the objects of the image the copy comes from, with a class filter. The
 * person ticks the objects to copy, or picks one class (which ticks that class alone), and the copy is staged exactly
 * as a full one is (`box-copy.js`): selected, not saved until an edit, a mark or Keep copy, one Undo takes it back.
 * The button is offered only while the copy works (an image to measure, an image that has objects, or no earlier
 * image with objects never offers a choice).
 * @module components/boxes/box-copy-pick
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { openDialog } from "../../shell/dialog.js";
import { icon } from "../../shell/icons.js";
import { showToast } from "../../shell/toast.js";
import { copyPrevious, copyView } from "./box-copy.js";

/**
 * Build the button of the bottom bar (its texts are written by `paintCopyPick`).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {HTMLElement} the button.
 */
export function buildCopyPick(s) {
  s.copyPick = el("button", { type: "button", class: "btn btn-secondary", id: "label-copy-pick", hidden: true, onclick: () => openCopyPick(s) }, icon("sliders"), el("span"));
  return s.copyPick;
}

/**
 * Draw the button: shown while the copy works, named for the image it copies from.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintCopyPick(s) {
  if (!s.copyPick) {
    return;  // the bar is not built yet
  }
  const view = copyView(s);
  const offered = !view.hidden && view.reason === null;
  s.copyPick.hidden = !offered;
  s.moreMenu?.classList.toggle("is-spare", offered);  // on a phone the empty menu gives its place to this button
  if (offered) {
    const hint = s.say("ui.boxes.copy.pick.hint", { name: view.source.name });
    s.copyPick.querySelector("span").textContent = s.say("ui.boxes.copy.pick.label");
    s.copyPick.title = hint;
    s.copyPick.setAttribute("aria-label", hint);
  }
}

/**
 * The shortcut of "Copy some", listed in the `?` dialog and the command palette (Shift + S; a plain S picks the SAM tool).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object} the shortcut, for `registerScopedHotkeys`.
 */
export function copyPickKey(s) {
  return {
    id: "label.copy_some",
    match: (event) => event.code === "KeyS" && event.shiftKey,
    label: "Shift + S",
    description: () => s.say("ui.boxes.keys.copy_pick"),
    handler: () => openCopyPick(s),
  };
}

/**
 * Say what an object of the list is: its place, its class and, in a segmentation type, its kind.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} item - the object of the source image.
 * @param {number} index - its place in the list, from 1.
 * @returns {string} for example `2. person` or `2. person, polygon`.
 */
function objectName(s, item, index) {
  const kind = s.shaped ? `, ${t(`ui.shapes.copy.pick.kind.${item.kind}`)}` : "";
  return `${formatNumber(index)}. ${s.byId.get(item.class_id).name}${kind}`;
}

/**
 * Build the class select: every class of the source image with how many objects it has.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object[]} items - the objects of the source image that can be copied.
 * @returns {HTMLSelectElement} the select (its value is a class id, or "" for all).
 */
function classSelect(s, items) {
  const counts = new Map();
  for (const item of items) {
    counts.set(item.class_id, (counts.get(item.class_id) ?? 0) + 1);
  }
  const options = [...counts].map(([id, count]) => el("option", { value: id, text: `${s.byId.get(id).name} (${formatNumber(count)})` }));
  return el("select", { class: "input", id: "copy-pick-class" }, el("option", { value: "", text: `${t("ui.boxes.copy.pick.all_classes")} (${formatNumber(items.length)})` }), ...options);
}

/**
 * Give the ids of the objects ticked in the list.
 * @param {Array<{item: Object, input: HTMLInputElement}>} rows - the rows of the list.
 * @returns {Set<string>} the ids, in the source image.
 */
function ticked(rows) {
  return new Set(rows.filter((row) => row.input.checked).map((row) => row.item.id));
}

/**
 * Write how many objects are ticked.
 * @param {HTMLElement} status - the line that says it.
 * @param {Array<{item: Object, input: HTMLInputElement}>} rows - the rows of the list.
 */
function paintCount(status, rows) {
  status.textContent = t("ui.boxes.copy.pick.count", { count: formatNumber(ticked(rows).size), total: formatNumber(rows.length) });
}

/**
 * Build the body of the dialog: the class select, the list of objects with a checkbox each, and the count.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{name: string}} source - the image the objects come from.
 * @param {Object[]} items - the objects that can be copied.
 * @returns {{body: HTMLElement, rows: Array<{item: Object, input: HTMLInputElement}>, status: HTMLElement}} the body,
 *   the rows of the list and the line of the count (the dialog writes its warning there).
 */
function pickBody(s, source, items) {
  const select = classSelect(s, items);
  const status = el("p", { class: "muted", role: "status" });
  const rows = items.map((item, at) => ({ item, input: el("input", { type: "checkbox", checked: true, value: item.id }), name: objectName(s, item, at + 1) }));
  select.addEventListener("change", () => {
    for (const row of rows) {
      row.input.checked = select.value === "" || row.item.class_id === select.value;
    }
    paintCount(status, rows);
  });
  const list = el("div", { class: "copy-pick-list", role: "group", "aria-label": t("ui.boxes.copy.pick.objects") });
  for (const row of rows) {
    row.input.addEventListener("change", () => paintCount(status, rows));
    list.append(el("label", { class: "check" }, row.input, el("span", { text: row.name })));
  }
  paintCount(status, rows);
  const field = el("div", { class: "field" }, el("label", { class: "field-label", for: "copy-pick-class", text: t("ui.boxes.copy.pick.class") }), select);
  const body = el("div", { class: "form" }, el("p", { text: s.say("ui.boxes.copy.pick.intro", { name: source.name }) }), field, list, status);
  return { body, rows, status };
}

/**
 * Copy the objects ticked in the dialog (its primary button).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Array<{item: Object, input: HTMLInputElement}>} rows - the rows of the list.
 * @param {HTMLElement} status - the line of the count, where the warning is written.
 * @returns {false|undefined} false (the dialog stays open) when nothing is ticked.
 */
function copyTicked(s, rows, status) {
  const ids = ticked(rows);
  if (ids.size === 0) {
    status.textContent = t("ui.boxes.copy.pick.none");
    return false;
  }
  copyPrevious(s, ids);
  return undefined;
}

/**
 * Open the dialog that picks what to copy, and copy it (the "Copy some" button).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Promise<void>} resolves when the dialog is open (or the reason there is none is said).
 */
export async function openCopyPick(s) {
  const view = copyView(s);
  if (view.hidden) {
    return;
  }
  if (view.reason !== null) {
    showToast(view.reason, { kind: "info", plain: true });
    return;
  }
  let from;
  try {
    from = await s.session.load(view.source.id);
  } catch {
    showToast(s.say("ui.boxes.copy.failed", { name: view.source.name }), { kind: "error", plain: true });
    return;
  }
  const items = from.boxes.filter((item) => s.byId.has(item.class_id));
  if (items.length === 0 || s.signal.aborted) {
    showToast(s.say("ui.boxes.copy.none"), { kind: "info", plain: true });
    return;
  }
  const { body, rows, status } = pickBody(s, view.source, items);
  openDialog({
    title: t("ui.boxes.copy.pick.title"),
    body,
    actions: [{ label: t("ui.boxes.copy.pick.go"), kind: "primary", onClick: () => copyTicked(s, rows, status) }],
  });
}
