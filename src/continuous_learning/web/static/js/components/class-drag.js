/**
 * Reorder the classes of the classes panel by dragging a row by its grip: the row follows the pointer and the order
 * is saved where it was dropped.
 * @module components/class-drag
 */

import { t } from "../shell/i18n.js";

/**
 * Listen to the drag of the rows of the list of classes.
 * @param {Object} s - the state of the panel (`list`, `classes`, `live`, and `dragged`: the row being dragged).
 * @param {Function} reorder - saves an order (`(order, keep)`) and resolves to true when it was saved.
 */
export function listenToDrag(s, reorder) {
  s.list.addEventListener("pointerdown", (event) => onGripDown(event));
  s.list.addEventListener("dragstart", (event) => onDragStart(s, event));
  s.list.addEventListener("dragover", (event) => onDragOver(s, event));
  s.list.addEventListener("drop", (event) => event.preventDefault());
  s.list.addEventListener("dragend", () => onDragEnd(s, reorder));
}

/**
 * Find the row the dragged row should go before.
 * @param {Object} s - the state of the panel.
 * @param {number} y - the vertical position of the pointer.
 * @returns {Element|null} the row to insert before, or null to put it last.
 */
function rowAfter(s, y) {
  const rows = [...s.list.querySelectorAll(".class-row:not(.is-dragging):not(.is-reserved)")];
  return rows.find((row) => y < row.getBoundingClientRect().top + row.offsetHeight / 2) ?? null;
}

/**
 * Let a row be dragged when the pointer goes down on its grip.
 * @param {PointerEvent} event - the pointer.
 */
function onGripDown(event) {
  const grip = event.target.closest(".class-grip");
  if (grip) {
    grip.closest(".class-row").draggable = true;
  }
}

/**
 * Start dragging a row.
 * @param {Object} s - the state of the panel.
 * @param {DragEvent} event - the drag.
 */
function onDragStart(s, event) {
  s.dragged = event.target.closest(".class-row");
  if (!s.dragged) {
    return;
  }
  event.dataTransfer.effectAllowed = "move";
  event.dataTransfer.setData("text/plain", s.dragged.dataset.class);
  s.dragged.classList.add("is-dragging");
}

/**
 * Move the dragged row under the pointer.
 * @param {Object} s - the state of the panel.
 * @param {DragEvent} event - the drag.
 */
function onDragOver(s, event) {
  if (!s.dragged) {
    return;
  }
  event.preventDefault();
  s.list.insertBefore(s.dragged, rowAfter(s, event.clientY));
}

/**
 * Save the order where the dragged row was dropped.
 * @param {Object} s - the state of the panel.
 * @param {Function} reorder - saves an order (`(order, keep)`) and resolves to true when it was saved.
 */
async function onDragEnd(s, reorder) {
  if (!s.dragged) {
    return;
  }
  const row = s.dragged;
  s.dragged = null;
  row.draggable = false;
  row.classList.remove("is-dragging");
  const order = [...s.list.querySelectorAll(".class-row")].map((entry) => entry.dataset.class);
  if (order.join() === s.classes.map((entry) => entry.id).join()) {
    return;
  }
  const saved = await reorder(order, { focus: row.dataset.class });
  if (saved) {
    const item = s.classes.find((entry) => entry.id === row.dataset.class);
    s.live.textContent = t("ui.class.moved", { name: item.name, position: order.indexOf(item.id) + 1, total: s.classes.length });
  }
}
