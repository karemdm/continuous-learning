/**
 * Continuous colour picker: a saturation / value area and a hue slider, both draggable with the mouse or a
 * finger and movable with the arrow keys (Shift: by 10; Page Up and Page Down: by 10; Home and End: the ends).
 * Each handle is a labelled `role="slider"` with a spoken value. Plain DOM and CSS, no library.
 * @module components/color-picker
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { areaKey, clamp, hexToHsv, hsvToHex, hueKey } from "./color-math.js";

/**
 * Stop a click that ends a drag from reaching the backdrop.
 * @param {Event} click - the click.
 */
function swallowClick(click) {
  click.stopPropagation();
}

/**
 * Move the handle to the pointer.
 * @param {{node: HTMLElement, onMove: Function}} s - the drag.
 * @param {PointerEvent} event - the pointer event.
 */
function followDrag(s, event) {
  const box = s.node.getBoundingClientRect();
  s.onMove(clamp((event.clientX - box.left) / box.width, 0, 1), clamp((event.clientY - box.top) / box.height, 0, 1));
}

/**
 * End a drag: a drag that ends over the backdrop must not read as a click on it (that closes the dialog).
 * @param {{node: HTMLElement, follow: Function, stop: Function}} s - the drag.
 */
function stopDrag(s) {
  window.addEventListener("click", swallowClick, { capture: true, once: true });
  setTimeout(() => window.removeEventListener("click", swallowClick, { capture: true }), 0);
  s.node.removeEventListener("pointermove", s.follow);
  s.node.removeEventListener("pointerup", s.stop);
  s.node.removeEventListener("pointercancel", s.stop);
}

/**
 * Start a drag with the main button: capture the pointer and follow it until it ends.
 * @param {{node: HTMLElement, follow: Function, stop: Function}} s - the drag.
 * @param {PointerEvent} event - the pointer event.
 */
function startDrag(s, event) {
  if (event.button > 0) {
    return;
  }
  event.preventDefault();
  s.node.setPointerCapture?.(event.pointerId);
  s.node.focus();
  s.follow(event);
  s.node.addEventListener("pointermove", s.follow);
  s.node.addEventListener("pointerup", s.stop);
  s.node.addEventListener("pointercancel", s.stop);
}

/**
 * Make an element follow a drag: the pointer is captured, so the handle keeps moving outside the element.
 * @param {HTMLElement} node - the draggable surface.
 * @param {Function} onMove - called with the pointer position as two shares (0 to 1) of the surface.
 */
function dragOn(node, onMove) {
  const s = { node, onMove, follow: null, stop: null };
  s.follow = followDrag.bind(null, s);
  s.stop = stopDrag.bind(null, s);
  node.addEventListener("pointerdown", (event) => startDrag(s, event));
}

/**
 * Draw both handles and the spoken values from the state.
 * @param {Object} s - the picker: `state`, `element`, `area`, `areaHandle`, `hue` and `hueHandle`.
 */
function paintPicker(s) {
  const { state } = s;
  s.element.style.setProperty("--hue", String(Math.round(state.h)));
  s.areaHandle.style.insetInlineStart = `${state.s}%`;
  s.areaHandle.style.insetBlockStart = `${100 - state.v}%`;
  s.areaHandle.style.setProperty("--c", hsvToHex(state.h, state.s, state.v));
  s.area.setAttribute("aria-valuenow", String(Math.round(state.s)));
  s.area.setAttribute(
    "aria-valuetext",
    t("ui.color.area_value", { saturation: Math.round(state.s), value: Math.round(state.v) }),
  );
  s.hueHandle.style.insetInlineStart = `${(state.h / 360) * 100}%`;
  s.hueHandle.style.setProperty("--c", hsvToHex(state.h, 100, 100));
  s.hue.setAttribute("aria-valuenow", String(Math.round(state.h)));
  s.hue.setAttribute("aria-valuetext", t("ui.color.hue_value", { hue: Math.round(state.h) }));
}

/**
 * Tell the owner the colour changed by the person.
 * @param {Object} s - the picker (see `paintPicker`), with `onChange`.
 */
function changed(s) {
  paintPicker(s);
  s.onChange(hsvToHex(s.state.h, s.state.s, s.state.v));
}

/**
 * Build the picker.
 * @param {Object} options - what to show.
 * @param {string|null} options.color - the colour to start from (`#rrggbb`), or null for a pleasant default.
 * @param {Function} options.onChange - called with the new lower case `#rrggbb` every time a person moves a handle.
 * @returns {{element: HTMLElement, set: Function}} the picker and `set(hex)`, which moves the handles to a colour
 *   typed or chosen elsewhere without calling `onChange` (and without losing the hue of a grey).
 */
export function createColorPicker({ color, onChange }) {
  const state = color ? hexToHsv(color) : { h: 210, s: 70, v: 90 };
  const areaHandle = el("span", { class: "picker-handle", "aria-hidden": "true" });
  const area = el(
    "div",
    {
      class: "picker-area",
      role: "slider",
      tabindex: "0",
      "aria-label": t("ui.color.area"),
      "aria-valuemin": "0",
      "aria-valuemax": "100",
    },
    areaHandle,
  );
  const hueHandle = el("span", { class: "picker-handle", "aria-hidden": "true" });
  const hue = el(
    "div",
    {
      class: "picker-hue",
      role: "slider",
      tabindex: "0",
      "aria-label": t("ui.color.hue"),
      "aria-orientation": "horizontal",
      "aria-valuemin": "0",
      "aria-valuemax": "360",
    },
    hueHandle,
  );
  const element = el("div", { class: "color-picker" }, area, hue);

  const s = { state, element, area, areaHandle, hue, hueHandle, onChange };

  dragOn(area, (x, y) => {
    state.s = x * 100;
    state.v = (1 - y) * 100;
    changed(s);
  });
  dragOn(hue, (x) => {
    state.h = x * 360;
    changed(s);
  });
  area.addEventListener("keydown", (event) => {
    const next = areaKey(event.key, event.shiftKey, state);
    if (next !== null) {
      event.preventDefault();
      Object.assign(state, next);
      changed(s);
    }
  });
  hue.addEventListener("keydown", (event) => {
    const next = hueKey(event.key, event.shiftKey, state.h);
    if (next !== null) {
      event.preventDefault();
      state.h = next;
      changed(s);
    }
  });
  paintPicker(s);

  return {
    element,
    set(hex) {
      if (hsvToHex(state.h, state.s, state.v) !== hex.toLowerCase()) {
        const next = hexToHsv(hex);
        // a grey or black has no hue of its own: keep the one the person had
        Object.assign(state, { s: next.s, v: next.v }, next.s === 0 || next.v === 0 ? {} : { h: next.h });
        paintPicker(s);
      }
    },
  };
}
