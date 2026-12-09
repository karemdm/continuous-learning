/**
 * The class bottom sheet of Draw mode (spec of issue #222): a panel that rises from the bottom of the screen over
 * the image, with a grab handle, a title and the class picker of the screen inside. It has three detents (25 %, 60 %
 * and 90 % of the screen): the handle is dragged to a detent, or tapped to go to the next one, and the search of the
 * picker has the focus at 90 %. A tap on the scrim, Esc or a drag below the lowest detent close it. The picker is the
 * one of the Classes tab, moved in while the sheet is open and put back when it closes, so a class is chosen,
 * searched and created in the same way everywhere.
 * @module components/draw-sheet
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/** The heights of the sheet as a share of the screen: the current class, the list, the list with the search. */
export const DETENTS = [0.25, 0.6, 0.9];
const CLOSE_BELOW = 0.15;
const TAP_PX = 6;

/**
 * Pick the detent nearest to a height.
 * @param {number} share - the height as a share of the screen, 0 to 1.
 * @returns {number} the index in `DETENTS`, or -1 when the sheet was dragged so low that it should close.
 */
export function nearestDetent(share) {
  if (share < CLOSE_BELOW) {
    return -1;
  }
  let best = 0;
  DETENTS.forEach((detent, index) => {
    if (Math.abs(detent - share) < Math.abs(DETENTS[best] - share)) {
      best = index;
    }
  });
  return best;
}

/**
 * Create the sheet.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.stage - the full-screen stage of Draw mode (the sheet is added to it).
 * @param {Function} options.onClose - called each time the sheet closes (the focus goes back to its button).
 * @returns {{open: Function, close: Function, isOpen: Function, refresh: Function}} the sheet.
 */
export function createDrawSheet({ stage, onClose }) {
  const grab = el("button", { type: "button", class: "draw-grab" }, el("span", { class: "draw-grab-bar", "aria-hidden": "true" }));
  const title = el("h2", { class: "draw-sheet-title" });
  const body = el("div", { class: "draw-sheet-body" });
  const sheet = el("div", { class: "draw-sheet", role: "dialog", "aria-modal": "true", tabindex: "-1", hidden: true }, grab, title, body);
  const scrim = el("div", { class: "draw-scrim", hidden: true });
  stage.append(scrim, sheet);
  const s = { stage, onClose, grab, title, body, sheet, scrim, detent: 1, home: null, content: null, drag: null };
  grab.addEventListener("pointerdown", (event) => startDrag(s, event));
  grab.addEventListener("pointermove", (event) => moveDrag(s, event));
  grab.addEventListener("pointerup", (event) => drop(s, event));
  grab.addEventListener("pointercancel", (event) => drop(s, event));
  grab.addEventListener("keydown", (event) => onGrabKey(s, event));
  scrim.addEventListener("click", () => close(s));
  sheet.addEventListener("keydown", (event) => onSheetKey(s, event));
  refresh(s);
  return {
    open: (picker, placeOfPicker) => open(s, picker, placeOfPicker),
    close: () => close(s),
    isOpen: () => !sheet.hidden,
    refresh: () => refresh(s),
  };
}

/**
 * Put the sheet at a detent.
 * @param {Object} s - the state of the sheet.
 * @param {number} index - the index in `DETENTS`.
 */
function setDetent(s, index) {
  s.detent = index;
  s.sheet.style.blockSize = `${DETENTS[index] * 100}%`;
  s.sheet.dataset.detent = String(index);
  if (index === DETENTS.length - 1) {
    s.body.querySelector(".picker-input")?.focus({ preventScroll: true });
  }
}

/**
 * Open the sheet with the picker in it.
 * @param {Object} s - the state of the sheet.
 * @param {HTMLElement} picker - the element of the class picker.
 * @param {HTMLElement} placeOfPicker - where the picker lives when the sheet is closed.
 */
function open(s, picker, placeOfPicker) {
  s.content = picker;
  s.home = placeOfPicker;
  s.body.replaceChildren(picker);
  s.sheet.hidden = false;
  s.scrim.hidden = false;
  setDetent(s, 1);
  s.sheet.focus({ preventScroll: true });
}

/**
 * Close the sheet and give the picker back to its place.
 * @param {Object} s - the state of the sheet.
 */
function close(s) {
  if (s.sheet.hidden) {
    return;
  }
  s.sheet.hidden = true;
  s.scrim.hidden = true;
  if (s.content !== null && s.home !== null) {
    s.home.append(s.content);
  }
  s.onClose();
}

/**
 * Start dragging the handle.
 * @param {Object} s - the state of the sheet.
 * @param {PointerEvent} event - the press.
 */
function startDrag(s, event) {
  s.grab.setPointerCapture(event.pointerId);
  s.drag = { y: event.clientY, height: s.sheet.getBoundingClientRect().height, moved: false };
  s.sheet.classList.add("is-dragging");
}

/**
 * Follow the pointer with the height of the sheet while the handle is dragged.
 * @param {Object} s - the state of the sheet.
 * @param {PointerEvent} event - the move.
 */
function moveDrag(s, event) {
  if (s.drag === null) {
    return;
  }
  const dy = event.clientY - s.drag.y;
  s.drag.moved = s.drag.moved || Math.abs(dy) >= TAP_PX;
  s.sheet.style.blockSize = `${Math.min(s.stage.clientHeight * DETENTS[2], Math.max(0, s.drag.height - dy))}px`;
}

/**
 * End a drag of the handle: a tap goes to the next detent, a drag to the nearest one, or closes the sheet.
 * @param {Object} s - the state of the sheet.
 * @param {PointerEvent} event - the release or the cancel.
 */
function drop(s, event) {
  if (s.drag === null) {
    return;
  }
  const moved = s.drag.moved;
  s.drag = null;
  s.sheet.classList.remove("is-dragging");
  if (event.type === "pointercancel") {
    setDetent(s, s.detent);
    return;
  }
  if (!moved) {
    setDetent(s, (s.detent + 1) % DETENTS.length);  // a tap goes to the next detent
    return;
  }
  const next = nearestDetent(s.sheet.getBoundingClientRect().height / s.stage.clientHeight);
  if (next === -1) {
    close(s);
  } else {
    setDetent(s, next);
  }
}

/**
 * Move the sheet one detent up or down with the arrows on the handle.
 * @param {Object} s - the state of the sheet.
 * @param {KeyboardEvent} event - the key.
 */
function onGrabKey(s, event) {
  if (event.key === "ArrowUp" || event.key === "ArrowDown") {
    event.preventDefault();
    setDetent(s, Math.min(DETENTS.length - 1, Math.max(0, s.detent + (event.key === "ArrowUp" ? 1 : -1))));
  }
}

/**
 * Close the sheet with Esc.
 * @param {Object} s - the state of the sheet.
 * @param {KeyboardEvent} event - the key.
 */
function onSheetKey(s, event) {
  if (event.key === "Escape") {
    event.preventDefault();
    event.stopPropagation();
    close(s);
  }
}

/**
 * Write the texts of the sheet (again after a change of the language).
 * @param {Object} s - the state of the sheet.
 */
function refresh(s) {
  s.title.textContent = t("ui.draw.sheet");
  s.sheet.setAttribute("aria-label", t("ui.draw.sheet"));
  s.grab.setAttribute("aria-label", t("ui.draw.sheet_grab"));
  s.grab.title = t("ui.draw.sheet_grab");
}
