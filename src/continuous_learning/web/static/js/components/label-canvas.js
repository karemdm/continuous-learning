/**
 * The big image of the Label screen: it fits the panel, zooms with the wheel (towards the pointer) and with a
 * two-finger pinch, pans by dragging when zoomed, and goes back to "fit" with a double click. A swipe sideways on
 * a fitted image on a touch screen asks for the next or the previous image. The thumbnail shows at once and is
 * replaced by the original when it has loaded, so moving through the queue feels immediate.
 *
 * The picture sits in a stack of layers that share one frame (the rectangle the fitted image covers), bottom to
 * top: `image`, `labels`, `suggestions`, `heatmap` and `handles` (docs/UX.md 4.1). Only the image layer is drawn
 * today; the others are empty containers a later tool fills (an SVG for shapes, a canvas for masks) in image
 * coordinates, so zoom and pan move every layer together and nothing is ever painted into the picture. A view-only
 * filter (brightness, contrast, gamma) applies to the image layer alone.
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
const SVG_NS = "http://www.w3.org/2000/svg";
/** The layers of the stack, bottom to top. */
export const LAYERS = ["image", "labels", "suggestions", "heatmap", "handles"];

let counter = 0;

/**
 * Create the canvas.
 * @param {Object} options - how it works.
 * @param {Function} options.onZoom - called with the zoom (1 is "fit") whenever it changes.
 * @param {Function} options.onSwipe - called with -1 (previous) or 1 (next) after a swipe on a fitted image.
 * @returns {Object} the canvas: `element`, `show`, `zoomBy`, `fit`, `zoom`, `preload`, `layer(name)` and
 *   `setTune(tune)`.
 */
export function createLabelCanvas({ onZoom, onSwipe }) {
  counter += 1;
  const filterId = `canvas-gamma-${counter}`;
  let size = null;
  let zoom = 1;
  let x = 0;
  let y = 0;
  let token = 0;
  const pointers = new Map();
  let gesture = null;

  const picture = el("img", { class: "canvas-img", alt: "", decoding: "async", draggable: "false" });
  const layers = new Map(LAYERS.map((name) => [name, el("div", { class: "canvas-layer", "data-layer": name })]));
  layers.get("image").append(picture);
  const frame = el("div", { class: "canvas-frame" }, ...layers.values());
  const stage = el("div", { class: "canvas-stage" }, frame);
  const failure = el("p", { class: "canvas-failure", role: "alert", hidden: true });
  // gamma has no CSS filter function: an SVG filter does it, with the exponent set from the slider
  const gamma = [..."RGB"].map((channel) => {
    const func = document.createElementNS(SVG_NS, `feFunc${channel}`);
    func.setAttribute("type", "gamma");
    func.setAttribute("amplitude", "1");
    func.setAttribute("offset", "0");
    func.setAttribute("exponent", "1");
    return func;
  });
  const transfer = document.createElementNS(SVG_NS, "feComponentTransfer");
  transfer.append(...gamma);
  const filter = document.createElementNS(SVG_NS, "filter");
  filter.setAttribute("id", filterId);
  filter.setAttribute("color-interpolation-filters", "sRGB");
  filter.append(transfer);
  const defs = document.createElementNS(SVG_NS, "svg");
  defs.setAttribute("class", "canvas-defs");
  defs.setAttribute("aria-hidden", "true");
  defs.setAttribute("focusable", "false");
  defs.append(filter);
  const element = el("div", { class: "canvas", tabindex: "-1" }, stage, failure, defs);

  /**
   * Put the frame over the rectangle that the fitted image covers (the whole panel until the size is known).
   */
  function placeFrame() {
    const box = element.getBoundingClientRect();
    if (!size || box.width === 0 || box.height === 0) {
      Object.assign(frame.style, { inset: "0", inlineSize: "", blockSize: "" });
      return;
    }
    const scale = Math.min(box.width / size.width, box.height / size.height);
    const width = size.width * scale;
    const height = size.height * scale;
    Object.assign(frame.style, {
      inset: "auto",
      insetInlineStart: `${(box.width - width) / 2}px`,
      insetBlockStart: `${(box.height - height) / 2}px`,
      inlineSize: `${width}px`,
      blockSize: `${height}px`,
    });
  }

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
    placeFrame();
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

  // the capture phase sees every finger, even when a tool above (the box editor) owns the first one and keeps the
  // event from the bubble phase: two fingers always make a pinch
  element.addEventListener("pointerdown", (event) => {
    pointers.set(event.pointerId, local(event));
    if (pointers.size === 2) {
      gesture = { kind: "pinch", ...pinch(), zoom };
    }
  }, true);
  element.addEventListener("pointerdown", (event) => {
    element.setPointerCapture(event.pointerId);
    if (pointers.size === 1) {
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
    // the finger left on the screen carries on as a pan from where it is, not from where the other one lifted
    const [left] = [...pointers.values()];
    const box = element.getBoundingClientRect();
    gesture = left && pointers.size === 1 ? { kind: "drag", startX: left.x + box.left, startY: left.y + box.top, x, y } : null;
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
     * @param {number} [options.width] - width of the original in pixels (sizes the layer frame).
     * @param {number} [options.height] - height of the original in pixels.
     */
    show({ thumb, src, alt, width, height }) {
      token += 1;
      const mine = token;
      size = width > 0 && height > 0 ? { width, height } : null;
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
     * Take the image away (the list is empty): nothing is left on screen that could be mistaken for the current one.
     */
    clear() {
      token += 1;
      size = null;
      zoom = 1;
      apply();
      failure.hidden = true;
      picture.removeAttribute("src");
      picture.alt = "";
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
    /**
     * Get a layer of the stack, to draw into it.
     * @param {"image"|"labels"|"suggestions"|"heatmap"|"handles"} name - the layer.
     * @returns {HTMLElement} its container, as big as the frame.
     */
    layer: (name) => layers.get(name),
    /**
     * Change how the image looks, without touching the file.
     * @param {{brightness: number, contrast: number, gamma: number}|null} tune - percentages and a gamma (1 is
     *   unchanged), or null to show the image as it is.
     */
    setTune(tune) {
      if (tune === null) {
        picture.style.filter = "";
        return;
      }
      gamma.forEach((func) => func.setAttribute("exponent", String(1 / tune.gamma)));
      picture.style.filter = `url(#${filterId}) brightness(${tune.brightness / 100}) contrast(${tune.contrast / 100})`;
    },
  };
}
