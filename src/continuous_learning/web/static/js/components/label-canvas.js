/**
 * The big image of the Label screen: it fits the panel, zooms with the wheel (towards the pointer) and with a
 * two-finger pinch, pans by dragging when zoomed, and goes back to "fit" with a double click. A swipe sideways on
 * a fitted image on a touch screen asks for the next or the previous image. The thumbnail shows at once and is
 * replaced by the original when it has loaded, so moving through the queue feels immediate.
 * @module components/label-canvas
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

const MIN_ZOOM = 1;
const MAX_ZOOM = 12;
const WHEEL_SPEED = 0.0018;
const BUTTON_STEP = 1.4;
const DOUBLE_CLICK_ZOOM = 2.5;
const SWIPE_PX = 70;

/**
 * Create the canvas.
 * @param {Object} options - how it works.
 * @param {Function} options.onZoom - called with the zoom (1 is "fit") whenever it changes.
 * @param {Function} options.onSwipe - called with -1 (previous) or 1 (next) after a swipe on a fitted image.
 * @returns {Object} the canvas: `element`, `show`, `zoomBy`, `fit`, `zoom` and `preload`.
 */
export function createLabelCanvas({ onZoom, onSwipe }) {
  let zoom = 1;
  let x = 0;
  let y = 0;
  let token = 0;
  const pointers = new Map();
  let gesture = null;

  const picture = el("img", { class: "canvas-img", alt: "", decoding: "async", draggable: "false" });
  const stage = el("div", { class: "canvas-stage" }, picture);
  const failure = el("p", { class: "canvas-failure", role: "alert", hidden: true });
  const element = el("div", { class: "canvas", tabindex: "-1" }, stage, failure);

  /**
   * Keep the image from being dragged out of the panel.
   */
  function clamp() {
    const box = element.getBoundingClientRect();
    x = Math.min(0, Math.max(box.width * (1 - zoom), x));
    y = Math.min(0, Math.max(box.height * (1 - zoom), y));
    if (zoom === 1) {
      x = 0;
      y = 0;
    }
  }

  /**
   * Draw the current zoom and position.
   */
  function apply() {
    clamp();
    stage.style.transform = `translate(${x}px, ${y}px) scale(${zoom})`;
    element.classList.toggle("is-zoomed", zoom > 1);
    onZoom(zoom);
  }

  /**
   * Zoom keeping the point under the pointer where it is.
   * @param {number} factor - multiply the zoom by this.
   * @param {number} [px] - x of the point, in the panel (default: its centre).
   * @param {number} [py] - y of the point, in the panel (default: its centre).
   */
  function zoomAt(factor, px, py) {
    const box = element.getBoundingClientRect();
    const cx = px ?? box.width / 2;
    const cy = py ?? box.height / 2;
    const next = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom * factor));
    x = cx - ((cx - x) * next) / zoom;
    y = cy - ((cy - y) * next) / zoom;
    zoom = next;
    apply();
  }

  /**
   * Position of an event inside the panel.
   * @param {PointerEvent|WheelEvent|MouseEvent} event - the event.
   * @returns {{x: number, y: number}} the position.
   */
  function local(event) {
    const box = element.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  }

  /**
   * Distance and middle of the two fingers on the screen.
   * @returns {{distance: number, x: number, y: number}} the pinch.
   */
  function pinch() {
    const [a, b] = [...pointers.values()];
    return { distance: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  }

  element.addEventListener("wheel", (event) => {
    event.preventDefault();
    const at = local(event);
    zoomAt(Math.exp(-event.deltaY * WHEEL_SPEED * (event.deltaMode === 1 ? 16 : 1)), at.x, at.y);
  }, { passive: false });

  element.addEventListener("pointerdown", (event) => {
    element.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, local(event));
    if (pointers.size === 2) {
      gesture = { kind: "pinch", ...pinch(), zoom };
    } else if (pointers.size === 1) {
      gesture = { kind: "drag", startX: event.clientX, startY: event.clientY, x, y };
    }
  });
  element.addEventListener("pointermove", (event) => {
    if (!pointers.has(event.pointerId)) {
      return;
    }
    pointers.set(event.pointerId, local(event));
    if (gesture?.kind === "pinch" && pointers.size === 2) {
      const now = pinch();
      const target = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, gesture.zoom * (now.distance / gesture.distance)));
      zoomAt(target / zoom, now.x, now.y);
    } else if (gesture?.kind === "drag" && zoom > 1) {
      x = gesture.x + (event.clientX - gesture.startX);
      y = gesture.y + (event.clientY - gesture.startY);
      apply();
    }
  });
  const release = (event) => {
    if (gesture?.kind === "drag" && zoom === 1 && pointers.size === 1 && event.type === "pointerup") {
      const dx = event.clientX - gesture.startX;
      const dy = event.clientY - gesture.startY;
      if (Math.abs(dx) > SWIPE_PX && Math.abs(dx) > Math.abs(dy) * 1.5) {
        onSwipe(dx < 0 ? 1 : -1);
      }
    }
    pointers.delete(event.pointerId);
    gesture = pointers.size === 1 ? { kind: "drag", startX: event.clientX, startY: event.clientY, x, y } : null;
  };
  element.addEventListener("pointerup", release);
  element.addEventListener("pointercancel", release);
  element.addEventListener("dblclick", (event) => {
    if (zoom > 1) {
      zoom = 1;
      apply();
    } else {
      const at = local(event);
      zoomAt(DOUBLE_CLICK_ZOOM, at.x, at.y);
    }
  });
  new ResizeObserver(apply).observe(element);

  return {
    element,
    /**
     * Show an image: the thumbnail first, then the original.
     * @param {Object} options - the image.
     * @param {string} options.thumb - address of the thumbnail.
     * @param {string} options.src - address of the original.
     * @param {string} options.alt - the text alternative (name and class).
     */
    show({ thumb, src, alt }) {
      token += 1;
      const mine = token;
      zoom = 1;
      apply();
      failure.hidden = true;
      picture.alt = alt;
      picture.classList.add("is-loading");
      picture.src = thumb;
      const original = new Image();
      original.addEventListener("load", () => {
        if (mine === token) {
          picture.src = src;
          picture.classList.remove("is-loading");
        }
      });
      original.addEventListener("error", () => {
        if (mine === token) {
          picture.classList.remove("is-loading");
          failure.textContent = t("ui.label.image_failed");
          failure.hidden = false;
        }
      });
      original.src = src;
    },
    /**
     * Preload an original so the next image shows at once.
     * @param {string} src - address of the original.
     */
    preload(src) {
      new Image().src = src;
    },
    /**
     * Zoom by a step from the centre (the buttons and the + and - keys).
     * @param {number} direction - 1 to zoom in, -1 to zoom out.
     */
    zoomBy: (direction) => zoomAt(direction > 0 ? BUTTON_STEP : 1 / BUTTON_STEP),
    /**
     * Go back to the image fitted in the panel.
     */
    fit() {
      zoom = 1;
      apply();
    },
    zoom: () => zoom,
  };
}
