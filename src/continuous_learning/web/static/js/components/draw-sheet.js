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
  let detent = 1;
  let home = null;
  let content = null;
  const grab = el("button", { type: "button", class: "draw-grab" }, el("span", { class: "draw-grab-bar", "aria-hidden": "true" }));
  const title = el("h2", { class: "draw-sheet-title" });
  const body = el("div", { class: "draw-sheet-body" });
  const sheet = el("div", { class: "draw-sheet", role: "dialog", "aria-modal": "true", tabindex: "-1", hidden: true }, grab, title, body);
  const scrim = el("div", { class: "draw-scrim", hidden: true });
  stage.append(scrim, sheet);

  /**
   * Put the sheet at a detent.
   * @param {number} index - the index in `DETENTS`.
   */
  function setDetent(index) {
    detent = index;
    sheet.style.blockSize = `${DETENTS[index] * 100}%`;
    sheet.dataset.detent = String(index);
    if (index === DETENTS.length - 1) {
      body.querySelector(".picker-input")?.focus({ preventScroll: true });
    }
  }

  /**
   * Close the sheet and give the picker back to its place.
   */
  function close() {
    if (sheet.hidden) {
      return;
    }
    sheet.hidden = true;
    scrim.hidden = true;
    if (content !== null && home !== null) {
      home.append(content);
    }
    onClose();
  }

  let drag = null;
  grab.addEventListener("pointerdown", (event) => {
    grab.setPointerCapture(event.pointerId);
    drag = { y: event.clientY, height: sheet.getBoundingClientRect().height, moved: false };
    sheet.classList.add("is-dragging");
  });
  grab.addEventListener("pointermove", (event) => {
    if (drag === null) {
      return;
    }
    const dy = event.clientY - drag.y;
    drag.moved = drag.moved || Math.abs(dy) >= TAP_PX;
    sheet.style.blockSize = `${Math.min(stage.clientHeight * DETENTS[2], Math.max(0, drag.height - dy))}px`;
  });
  const drop = (event) => {
    if (drag === null) {
      return;
    }
    const moved = drag.moved;
    drag = null;
    sheet.classList.remove("is-dragging");
    if (event.type === "pointercancel") {
      setDetent(detent);
      return;
    }
    if (!moved) {
      setDetent((detent + 1) % DETENTS.length);  // a tap goes to the next detent
      return;
    }
    const next = nearestDetent(sheet.getBoundingClientRect().height / stage.clientHeight);
    if (next === -1) {
      close();
    } else {
      setDetent(next);
    }
  };
  grab.addEventListener("pointerup", drop);
  grab.addEventListener("pointercancel", drop);
  grab.addEventListener("keydown", (event) => {
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      setDetent(Math.min(DETENTS.length - 1, Math.max(0, detent + (event.key === "ArrowUp" ? 1 : -1))));
    }
  });
  scrim.addEventListener("click", close);
  sheet.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      close();
    }
  });

  /**
   * Write the texts of the sheet (again after a change of the language).
   */
  function refresh() {
    title.textContent = t("ui.draw.sheet");
    sheet.setAttribute("aria-label", t("ui.draw.sheet"));
    grab.setAttribute("aria-label", t("ui.draw.sheet_grab"));
    grab.title = t("ui.draw.sheet_grab");
  }
  refresh();

  return {
    /**
     * Open the sheet with the picker in it.
     * @param {HTMLElement} picker - the element of the class picker.
     * @param {HTMLElement} placeOfPicker - where the picker lives when the sheet is closed.
     */
    open(picker, placeOfPicker) {
      content = picker;
      home = placeOfPicker;
      body.replaceChildren(picker);
      sheet.hidden = false;
      scrim.hidden = false;
      setDetent(1);
      sheet.focus({ preventScroll: true });
    },
    close,
    isOpen: () => !sheet.hidden,
    refresh,
  };
}
