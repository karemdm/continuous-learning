/**
 * The splitter between the image and the side panel of the Label workspace: drag it, or focus it and use the arrow
 * keys, to make the panel wider or narrower. The width is kept in the browser; until it is changed, the panel takes
 * a share of a wide window. On narrower screens the panel is not beside the image, so the splitter is hidden there
 * (by CSS).
 * @module components/label/label-splitter
 */

import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";

const KEY = "label_side";

/** The narrowest, the default and the widest side panel, in pixels. */
export const SIDE_WIDTH = { min: 240, default: 280, max: 520 };

const STEP = 16;

/** The share of the window the panel takes until its width is changed, and the widest it gets that way. */
const SHARE = { of: 0.18, max: 360 };

/**
 * Keep a width inside the allowed range.
 * @param {number} value - the wanted width in pixels.
 * @returns {number} the width, whole pixels between the narrowest and the widest (the default for a non-number).
 */
export function clampWidth(value) {
  if (!Number.isFinite(value)) {
    return SIDE_WIDTH.default;
  }
  return Math.min(SIDE_WIDTH.max, Math.max(SIDE_WIDTH.min, Math.round(value)));
}

/**
 * The width of a panel nobody resized: a share of the window, never narrower than the default.
 * @param {number} viewport - the width of the window in pixels.
 * @returns {number} the width in whole pixels (the default for a non-number).
 */
export function defaultWidth(viewport) {
  const wanted = Number.isFinite(viewport) ? viewport * SHARE.of : SIDE_WIDTH.default;
  return Math.round(Math.min(SHARE.max, Math.max(SIDE_WIDTH.default, wanted)));
}

/**
 * Give the width to the layout and write it on the handle.
 * @param {{width: number, handle: HTMLElement, layout: HTMLElement}} bar - the width and the two elements.
 */
function applyWidth({ width, handle, layout }) {
  layout.style.setProperty("--side-w", `${width}px`);
  handle.setAttribute("aria-valuenow", String(width));
}

/**
 * Write the texts of the handle.
 * @param {HTMLElement} handle - the separator element.
 */
function paintHandle(handle) {
  handle.setAttribute("aria-label", t("ui.label.resize"));
}

/**
 * Set a new width and keep it.
 * @param {{width: number, handle: HTMLElement, layout: HTMLElement}} bar - the width and the two elements.
 * @param {number} next - the wanted width in pixels.
 */
function changeWidth(bar, next) {
  bar.width = clampWidth(next);
  applyWidth(bar);
  writeSetting(KEY, String(bar.width));
}

/**
 * Make an element the splitter of the workspace.
 * @param {Object} options - what it controls.
 * @param {HTMLElement} options.handle - the separator element (it gets its role, its label and its values).
 * @param {HTMLElement} options.layout - the element whose custom property `--side-w` is the width of the panel.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @returns {{refresh: Function}} `refresh()` writes the label again after a language change.
 */
export function mountSplitter({ handle, layout, signal }) {
  const kept = readSetting(KEY, "");
  const bar = { width: kept ? clampWidth(Number(kept)) : defaultWidth(window.innerWidth), handle, layout };
  const change = (next) => changeWidth(bar, next);

  handle.setAttribute("role", "separator");
  handle.setAttribute("aria-orientation", "vertical");
  handle.setAttribute("aria-valuemin", String(SIDE_WIDTH.min));
  handle.setAttribute("aria-valuemax", String(SIDE_WIDTH.max));
  handle.tabIndex = 0;
  handle.addEventListener(
    "pointerdown",
    (event) => {
      handle.setPointerCapture(event.pointerId);
      handle.dataset.dragging = "true";
    },
    { signal },
  );
  handle.addEventListener(
    "pointermove",
    (event) => {
      if (handle.dataset.dragging) {
        change(layout.getBoundingClientRect().right - event.clientX);
      }
    },
    { signal },
  );
  const stop = () => delete handle.dataset.dragging;
  handle.addEventListener("pointerup", stop, { signal });
  handle.addEventListener("pointercancel", stop, { signal });
  handle.addEventListener(
    "keydown",
    (event) => {
      const next = { ArrowLeft: bar.width + STEP, ArrowRight: bar.width - STEP, Home: SIDE_WIDTH.min, End: SIDE_WIDTH.max }[event.key];
      if (next !== undefined) {
        event.preventDefault();
        change(next);
      }
    },
    { signal },
  );
  handle.addEventListener("dblclick", () => change(defaultWidth(window.innerWidth)), { signal });
  applyWidth(bar);
  paintHandle(handle);
  return { refresh: () => paintHandle(handle) };
}
