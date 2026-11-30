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
 * Make an element follow a drag: the pointer is captured, so the handle keeps moving outside the element.
 * @param {HTMLElement} node - the draggable surface.
 * @param {Function} onMove - called with the pointer position as two shares (0 to 1) of the surface.
 */
function dragOn(node, onMove) {
  const follow = (event) => {
    const box = node.getBoundingClientRect();
    onMove(clamp((event.clientX - box.left) / box.width, 0, 1), clamp((event.clientY - box.top) / box.height, 0, 1));
  };
  node.addEventListener("pointerdown", (event) => {
    if (event.button > 0) {
      return;
    }
    event.preventDefault();
    node.setPointerCapture?.(event.pointerId);
    node.focus();
    follow(event);
    const stop = () => {
      // a drag that ends over the backdrop must not read as a click on it (that closes the dialog)
      const swallow = (click) => click.stopPropagation();
      window.addEventListener("click", swallow, { capture: true, once: true });
      setTimeout(() => window.removeEventListener("click", swallow, { capture: true }), 0);
      node.removeEventListener("pointermove", follow);
      node.removeEventListener("pointerup", stop);
      node.removeEventListener("pointercancel", stop);
    };
    node.addEventListener("pointermove", follow);
    node.addEventListener("pointerup", stop);
    node.addEventListener("pointercancel", stop);
  });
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

  /** Draw both handles and the spoken values from the state. */
  function paint() {
    element.style.setProperty("--hue", String(Math.round(state.h)));
    areaHandle.style.insetInlineStart = `${state.s}%`;
    areaHandle.style.insetBlockStart = `${100 - state.v}%`;
    areaHandle.style.setProperty("--c", hsvToHex(state.h, state.s, state.v));
    area.setAttribute("aria-valuenow", String(Math.round(state.s)));
    area.setAttribute(
      "aria-valuetext",
      t("ui.color.area_value", { saturation: Math.round(state.s), value: Math.round(state.v) }),
    );
    hueHandle.style.insetInlineStart = `${(state.h / 360) * 100}%`;
    hueHandle.style.setProperty("--c", hsvToHex(state.h, 100, 100));
    hue.setAttribute("aria-valuenow", String(Math.round(state.h)));
    hue.setAttribute("aria-valuetext", t("ui.color.hue_value", { hue: Math.round(state.h) }));
  }

  /** Tell the owner the colour changed by the person. */
  function changed() {
    paint();
    onChange(hsvToHex(state.h, state.s, state.v));
  }

  dragOn(area, (x, y) => {
    state.s = x * 100;
    state.v = (1 - y) * 100;
    changed();
  });
  dragOn(hue, (x) => {
    state.h = x * 360;
    changed();
  });
  area.addEventListener("keydown", (event) => {
    const next = areaKey(event.key, event.shiftKey, state);
    if (next !== null) {
      event.preventDefault();
      Object.assign(state, next);
      changed();
    }
  });
  hue.addEventListener("keydown", (event) => {
    const next = hueKey(event.key, event.shiftKey, state.h);
    if (next !== null) {
      event.preventDefault();
      state.h = next;
      changed();
    }
  });
  paint();

  return {
    element,
    set(hex) {
      if (hsvToHex(state.h, state.s, state.v) !== hex.toLowerCase()) {
        const next = hexToHsv(hex);
        // a grey or black has no hue of its own: keep the one the person had
        Object.assign(state, { s: next.s, v: next.v }, next.s === 0 || next.v === 0 ? {} : { h: next.h });
        paint();
      }
    },
  };
}
