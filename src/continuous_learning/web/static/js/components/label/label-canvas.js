/**
 * The big image of the Label screen: it fits the panel, zooms with the wheel (towards the pointer) and with a
 * two-finger pinch, pans by dragging when zoomed, and goes back to "fit" with a double click. A swipe sideways on
 * a fitted image on a touch screen asks for the next or the previous image. The thumbnail shows at once and is
 * replaced by the screen-sized picture when it has loaded and been decoded, so moving through the queue feels
 * immediate and a large picture never paints a black frame. The original replaces it only when a zoom stops where
 * the screen-sized picture has fewer pixels than the screen shows; the layers are placed by the size of the
 * original, so every picture lines up with them.
 *
 * The picture sits in a stack of layers that share one frame (the rectangle the fitted image covers), bottom to
 * top: `image`, `labels`, `suggestions`, `errors`, `heatmap` and `handles` (docs/UX.md 4.1). Only the image layer is drawn
 * today; the others are empty containers a later tool fills (an SVG for shapes, a canvas for masks) in image
 * coordinates, so zoom and pan move every layer together and nothing is ever painted into the picture. A view-only
 * filter (brightness, contrast, gamma) applies to the image layer alone.
 * @module components/label/label-canvas
 */

import { api, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";

const MIN_ZOOM = 1;
const MAX_ZOOM = 12;
const WHEEL_SPEED = 0.0018;
const BUTTON_STEP = 1.4;
const DOUBLE_CLICK_ZOOM = 2.5;
/** The share of the panel an object framed with `frame` takes (its larger side). */
const FRAME_SHARE = 0.4;
const SWIPE_PX = 70;
const TAP_PX = 10;  // a finger that moves less than this and lifts within TAP_MS made a tap
const TAP_MS = 350;
const DOUBLE_TAP_MS = 400;
const DOUBLE_TAP_PX = 40;
/** How long the stage stays a moving layer after the last change of zoom or position, before it is drawn sharp. */
const SHARP_MS = 160;
const SVG_NS = "http://www.w3.org/2000/svg";
/** The layers of the stack, bottom to top. */
const LAYERS = ["image", "labels", "suggestions", "errors", "heatmap", "handles"];

let counter = 0;

/**
 * Create the canvas.
 * @param {Object} options - how it works.
 * @param {Function} options.onZoom - called with the zoom (1 is "fit") and whether an image is on screen, whenever
 *   the zoom changes.
 * @param {Function} options.onSwipe - called with -1 (previous) or 1 (next) after a finger or a pen swipes a fitted image.
 * @param {Function} [options.onDoubleTap] - called after two quick taps of a finger; it gives true when it used them
 *   (then the image does not zoom).
 * @returns {Object} the canvas: `element`, `show`, `zoomBy`, `fit`, `frame(area)`, `zoom`, `preload`,
 *   `layer(name)` and `setTune(tune)`.
 */
export function createLabelCanvas({ onZoom, onSwipe, onDoubleTap = () => false }) {
  counter += 1;
  const s = createState(`canvas-gamma-${counter}`, onZoom, onSwipe, onDoubleTap);
  const { element } = s;
  element.addEventListener("wheel", (event) => onWheel(s, event), { passive: false });
  // the capture phase sees every finger, even when a tool above (the box editor) owns the first one and keeps the
  // event from the bubble phase: two fingers always make a pinch
  element.addEventListener("pointerdown", (event) => onFingerDown(s, event), true);
  element.addEventListener("pointerdown", (event) => onPointerDown(s, event));
  element.addEventListener("pointermove", (event) => onPointerMove(s, event));
  element.addEventListener("pointerup", (event) => release(s, event));
  element.addEventListener("pointercancel", (event) => release(s, event));
  element.addEventListener("dblclick", (event) => onDoubleClick(s, event));
  new ResizeObserver(() => apply(s)).observe(element);
  return {
    element,
    show: (image) => show(s, image),
    clear: () => clear(s),
    preload: (src) => preload(src),
    zoomBy: (direction) => zoomAt(s, direction > 0 ? BUTTON_STEP : 1 / BUTTON_STEP),
    fit: () => fit(s),
    frame: (area) => frameArea(s, area),
    zoom: () => s.zoom,
    layer: (name) => s.layers.get(name),
    setTune: (tune) => setTune(s, tune),
  };
}

/**
 * Make the state of the canvas and its elements.
 * @param {string} filterId - the id of the SVG filter of the gamma.
 * @param {Function} onZoom - called with the zoom and whether an image is on screen whenever the zoom changes.
 * @param {Function} onSwipe - called with -1 or 1 after a finger or a pen swipes a fitted image.
 * @param {Function} onDoubleTap - called after two quick taps of a finger.
 * @returns {Object} the state: `shown` tells whether an image is on screen, `lastTap` is where and when the last
 *   tap of a finger ended, `placedFor` the panel size the frame was last placed for, `settling` the animation frame
 *   that checks the frame again and `sharpen` the timer that draws the stage again at its zoom once it stops moving;
 *   `original` is the address of the original of the image shown and `full` tells whether it was asked for.
 */
function createState(filterId, onZoom, onSwipe, onDoubleTap) {
  const s = { filterId, onZoom, onSwipe, onDoubleTap, size: null, shown: false, zoom: 1, x: 0, y: 0, token: 0, pointers: new Map() };
  Object.assign(s, { gesture: null, lastTap: null, tapUsedAt: 0, tapStart: null, placedFor: "", settling: 0, sharpen: 0 });
  Object.assign(s, { original: "", full: true });
  s.picture = el("img", { class: "canvas-img", alt: "", decoding: "async", draggable: "false" });
  s.layers = new Map(LAYERS.map((name) => [name, el("div", { class: "canvas-layer", "data-layer": name })]));
  s.layers.get("image").append(s.picture);
  s.frame = el("div", { class: "canvas-frame" }, ...s.layers.values());
  s.stage = el("div", { class: "canvas-stage" }, s.frame);
  s.failure = el("p", { class: "canvas-failure", role: "alert", hidden: true });
  // above the stage until the first picture is there: it takes the pointer, so nothing is drawn on a black canvas
  s.waiting = el("div", { class: "canvas-loading", role: "status", hidden: true }, el("span", { class: "canvas-loading-dot", "aria-hidden": "true" }), el("span", { text: t("ui.label.image_loading") }));
  s.picture.addEventListener("load", () => {
    s.waiting.hidden = true;
    sharpenFromOriginal(s);
  });
  s.picture.addEventListener("error", () => { s.waiting.hidden = true; });
  // gamma has no CSS filter function: an SVG filter does it, with the exponent set from the slider
  s.gamma = [..."RGB"].map(gammaFunction);
  s.element = el("div", { class: "canvas", tabindex: "-1" }, s.stage, s.waiting, s.failure, gammaFilter(filterId, s.gamma));
  return s;
}

/**
 * Build the gamma function of one channel.
 * @param {string} channel - "R", "G" or "B".
 * @returns {SVGElement} the `feFunc` element, with an exponent of 1.
 */
function gammaFunction(channel) {
  const func = document.createElementNS(SVG_NS, `feFunc${channel}`);
  func.setAttribute("type", "gamma");
  func.setAttribute("amplitude", "1");
  func.setAttribute("offset", "0");
  func.setAttribute("exponent", "1");
  return func;
}

/**
 * Build the hidden SVG that holds the filter of the gamma.
 * @param {string} filterId - the id of the filter.
 * @param {SVGElement[]} gamma - the functions of the three channels.
 * @returns {SVGElement} the `svg` element.
 */
function gammaFilter(filterId, gamma) {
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
  return defs;
}

/**
 * Put the frame over the rectangle that the fitted image covers (the whole panel until the size is known).
 * @param {Object} s - the state of the canvas.
 */
function placeFrame(s) {
  const { size, frame } = s;
  const box = s.element.getBoundingClientRect();
  s.placedFor = `${box.width}x${box.height}`;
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
 * Place the frame again on the next animation frame when the panel has another size by then. A new image is
 * shown while the strips around the panel are being redrawn (the review strip, the slider row): the panel is
 * measured in that passing state, and when it is back to its size before the change the resize observer never
 * fires, so the image would stay fitted to a height it does not have.
 * @param {Object} s - the state of the canvas.
 */
function settle(s) {
  if (!s.settling) {
    s.settling = requestAnimationFrame(() => settled(s));
  }
}

/**
 * Check the size of the panel on the animation frame after a change, and draw again when it moved.
 * @param {Object} s - the state of the canvas.
 */
function settled(s) {
  s.settling = 0;
  const box = s.element.getBoundingClientRect();
  if (`${box.width}x${box.height}` !== s.placedFor) {
    apply(s);
  }
}

/**
 * Make the stage a moving layer while the zoom or the position changes, and a still one a moment after: a moving
 * layer keeps the pixels it was drawn with and only scales them (smooth, but a large image zoomed in looks
 * blurred), so the still stage is drawn again at its zoom, from the full image.
 * @param {Object} s - the state of the canvas.
 */
function moving(s) {
  s.stage.classList.add("is-moving");
  clearTimeout(s.sharpen);
  s.sharpen = setTimeout(() => stopped(s), SHARP_MS);
}

/**
 * Draw the stage sharp once it stops moving, from the original when the zoom needs more pixels.
 * @param {Object} s - the state of the canvas.
 */
function stopped(s) {
  s.stage.classList.remove("is-moving");
  sharpenFromOriginal(s);
}

/**
 * Tell whether the picture on screen has fewer pixels than the screen shows it with, and the original has more.
 * @param {Object} s - the state of the canvas.
 * @returns {boolean} true when the original should replace the screen-sized picture.
 */
function needsOriginal(s) {
  const { picture } = s;
  if (s.full || !s.size || picture.classList.contains("is-loading") || !picture.complete || !picture.naturalWidth) {
    return false;  // already asked for, no size known, or the thumbnail or a picture still loading is on screen
  }
  const shown = s.frame.getBoundingClientRect().width * (window.devicePixelRatio || 1);
  return shown > picture.naturalWidth && picture.naturalWidth < s.size.width;
}

/**
 * Swap the original in, once it is decoded, when the zoom needs more pixels than the screen-sized picture has.
 * @param {Object} s - the state of the canvas.
 */
function sharpenFromOriginal(s) {
  if (!needsOriginal(s)) {
    return;
  }
  s.full = true;
  const { token, original: src } = s;
  const original = new Image();
  original.src = src;
  // a failure leaves the screen-sized picture on screen
  original.decode().then(() => {
    if (token === s.token) {
      s.picture.src = src;
    }
  }, () => {});
}

/**
 * Keep the image from being dragged out of the panel.
 * @param {Object} s - the state of the canvas.
 */
function clamp(s) {
  const box = s.element.getBoundingClientRect();
  s.x = Math.min(0, Math.max(box.width * (1 - s.zoom), s.x));
  s.y = Math.min(0, Math.max(box.height * (1 - s.zoom), s.y));
  if (s.zoom === 1) {
    s.x = 0;
    s.y = 0;
  }
}

/**
 * Draw the current zoom and position.
 * @param {Object} s - the state of the canvas.
 */
function apply(s) {
  placeFrame(s);
  clamp(s);
  s.stage.style.transform = `translate(${s.x}px, ${s.y}px) scale(${s.zoom})`;
  moving(s);
  s.element.classList.toggle("is-zoomed", s.zoom > 1);
  s.onZoom(s.zoom, s.shown);
  settle(s);
}

/**
 * Go back to the image fitted in the panel.
 * @param {Object} s - the state of the canvas.
 */
function fit(s) {
  s.zoom = 1;
  apply(s);
}

/**
 * Zoom on an area of the image and centre it: a small object fills a good part of the panel (never zoomed out
 * below fit, so a large one is only centred as far as the image allows).
 * @param {Object} s - the state of the canvas.
 * @param {number[]} area - the area, relative `[x, y, w, h]`.
 */
function frameArea(s, area) {
  const box = s.element.getBoundingClientRect();
  if (!s.shown || !s.size || box.width === 0 || box.height === 0) {
    return;
  }
  const scale = Math.min(box.width / s.size.width, box.height / s.size.height);
  const width = s.size.width * scale;
  const height = s.size.height * scale;
  const [x, y, w, h] = area;
  const fill = Math.min(box.width / Math.max(w * width, 1), box.height / Math.max(h * height, 1)) * FRAME_SHARE;
  s.zoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, fill));
  s.x = box.width / 2 - s.zoom * ((box.width - width) / 2 + (x + w / 2) * width);
  s.y = box.height / 2 - s.zoom * ((box.height - height) / 2 + (y + h / 2) * height);
  apply(s);
}

/**
 * Zoom keeping the point under the pointer where it is.
 * @param {Object} s - the state of the canvas.
 * @param {number} factor - multiply the zoom by this.
 * @param {number} [px] - x of the point, in the panel (default: its centre).
 * @param {number} [py] - y of the point, in the panel (default: its centre).
 */
function zoomAt(s, factor, px, py) {
  if (!s.shown) {
    return;  // an empty panel has nothing to zoom
  }
  const box = s.element.getBoundingClientRect();
  const cx = px ?? box.width / 2;
  const cy = py ?? box.height / 2;
  const next = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, s.zoom * factor));
  s.x = cx - ((cx - s.x) * next) / s.zoom;
  s.y = cy - ((cy - s.y) * next) / s.zoom;
  s.zoom = next;
  apply(s);
}

/**
 * Position of an event inside the panel.
 * @param {Object} s - the state of the canvas.
 * @param {PointerEvent|WheelEvent|MouseEvent} event - the event.
 * @returns {{x: number, y: number}} the position.
 */
function local(s, event) {
  const box = s.element.getBoundingClientRect();
  return { x: event.clientX - box.left, y: event.clientY - box.top };
}

/**
 * Distance and middle of the two fingers on the screen.
 * @param {Object} s - the state of the canvas.
 * @returns {{distance: number, x: number, y: number}} the pinch.
 */
function pinch(s) {
  const [a, b] = [...s.pointers.values()];
  return { distance: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

/**
 * Count a lifted finger as a tap when it barely moved, and tell the screen when two taps follow each other.
 * @param {Object} s - the state of the canvas.
 * @param {PointerEvent} event - the pointerup.
 */
function countTap(s, event) {
  const { tapStart, lastTap } = s;
  const still = Math.hypot(event.clientX - tapStart.x, event.clientY - tapStart.y) < TAP_PX && event.timeStamp - tapStart.at < TAP_MS;
  if (!still) {
    s.lastTap = null;
    return;
  }
  const near = lastTap !== null && event.timeStamp - lastTap.at < DOUBLE_TAP_MS && Math.hypot(event.clientX - lastTap.x, event.clientY - lastTap.y) < DOUBLE_TAP_PX;
  s.lastTap = near ? null : { x: event.clientX, y: event.clientY, at: event.timeStamp };
  if (near && s.onDoubleTap()) {
    s.tapUsedAt = event.timeStamp;
  }
}

/**
 * Zoom with the wheel, around the pointer.
 * @param {Object} s - the state of the canvas.
 * @param {WheelEvent} event - the wheel.
 */
function onWheel(s, event) {
  event.preventDefault();
  const at = local(s, event);
  zoomAt(s, Math.exp(-event.deltaY * WHEEL_SPEED * (event.deltaMode === 1 ? 16 : 1)), at.x, at.y);
}

/**
 * Count a finger (capture phase): a second one starts a pinch.
 * @param {Object} s - the state of the canvas.
 * @param {PointerEvent} event - the pointerdown.
 */
function onFingerDown(s, event) {
  s.pointers.set(event.pointerId, local(s, event));
  s.tapStart = { x: event.clientX, y: event.clientY, at: event.timeStamp };
  if (s.pointers.size === 2) {
    s.gesture = { kind: "pinch", ...pinch(s), zoom: s.zoom };
    s.lastTap = null;
  }
}

/**
 * Start a drag with one pointer (a finger or a pen may swipe to another image; a mouse only pans a zoomed image).
 * @param {Object} s - the state of the canvas.
 * @param {PointerEvent} event - the pointerdown.
 */
function onPointerDown(s, event) {
  s.element.setPointerCapture(event.pointerId);
  if (s.pointers.size === 1) {
    s.gesture = { kind: "drag", startX: event.clientX, startY: event.clientY, x: s.x, y: s.y, swipes: event.pointerType !== "mouse" };
  }
}

/**
 * Pinch to zoom, or drag a zoomed image.
 * @param {Object} s - the state of the canvas.
 * @param {PointerEvent} event - the pointermove.
 */
function onPointerMove(s, event) {
  const { gesture } = s;
  if (!s.pointers.has(event.pointerId)) {
    return;
  }
  s.pointers.set(event.pointerId, local(s, event));
  if (gesture?.kind === "pinch" && s.pointers.size === 2) {
    const now = pinch(s);
    const target = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, gesture.zoom * (now.distance / gesture.distance)));
    zoomAt(s, target / s.zoom, now.x, now.y);
  } else if (gesture?.kind === "drag" && s.zoom > 1) {
    s.x = gesture.x + (event.clientX - gesture.startX);
    s.y = gesture.y + (event.clientY - gesture.startY);
    apply(s);
  }
}

/**
 * End a pointer: a swipe of a finger or a pen on a fitted image changes the image, a tap is counted, and a
 * finger left on the screen carries on as a pan.
 * @param {Object} s - the state of the canvas.
 * @param {PointerEvent} event - the pointerup or pointercancel.
 */
function release(s, event) {
  const { gesture, pointers } = s;
  if (gesture?.kind === "drag" && gesture.swipes && s.zoom === 1 && pointers.size === 1 && event.type === "pointerup") {
    const dx = event.clientX - gesture.startX;
    const dy = event.clientY - gesture.startY;
    if (Math.abs(dx) > SWIPE_PX && Math.abs(dx) > Math.abs(dy) * 1.5) {
      s.onSwipe(dx < 0 ? 1 : -1);
    }
  }
  if (event.pointerType === "touch" && event.type === "pointerup" && pointers.size === 1 && s.tapStart !== null) {
    countTap(s, event);
  }
  pointers.delete(event.pointerId);
  // the finger left on the screen carries on as a pan from where it is, not from where the other one lifted
  const [left] = [...pointers.values()];
  const box = s.element.getBoundingClientRect();
  s.gesture = left && pointers.size === 1 ? { kind: "drag", startX: left.x + box.left, startY: left.y + box.top, x: s.x, y: s.y, swipes: true } : null;
}

/**
 * Zoom in on a double click, or back to fit when zoomed.
 * @param {Object} s - the state of the canvas.
 * @param {MouseEvent} event - the double click.
 */
function onDoubleClick(s, event) {
  if (event.timeStamp - s.tapUsedAt < DOUBLE_TAP_MS) {
    return;  // the two taps were already used (they opened Draw mode)
  }
  if (s.zoom > 1) {
    fit(s);
  } else {
    const at = local(s, event);
    zoomAt(s, DOUBLE_CLICK_ZOOM, at.x, at.y);
  }
}

/**
 * Show the picture once it is decoded (unless another image was shown in the meantime).
 * @param {Object} s - the state of the canvas.
 * @param {number} mine - the token of the image.
 * @param {string} src - address of the picture.
 */
function loaded(s, mine, src) {
  if (mine === s.token) {
    s.picture.src = src;
    s.picture.classList.remove("is-loading");
  }
}

/** The answer of the server that says why a picture did not come, when it is not the generic "could not load". */
const TOLD_CODES = ["image_file_missing"];

/**
 * Say that the picture could not be read (unless another image was shown in the meantime). The address is asked
 * again for the reason: a file the app does not have (a project from an archive made without the images) says
 * how to bring it back.
 * @param {Object} s - the state of the canvas.
 * @param {number} mine - the token of the image.
 * @param {string} src - address of the picture.
 */
function notLoaded(s, mine, src) {
  if (mine !== s.token) {
    return;
  }
  s.picture.classList.remove("is-loading");
  s.failure.textContent = t("ui.label.image_failed");
  s.failure.hidden = false;
  api(src, { quiet: true }).catch((error) => {
    if (mine === s.token && TOLD_CODES.includes(error?.code)) {
      s.failure.textContent = errorText(error);
    }
  });
}

/**
 * Show an image: the thumbnail first, then the screen-sized picture (the original replaces it when a zoom needs it).
 * @param {Object} s - the state of the canvas.
 * @param {Object} image - the image.
 * @param {string} image.thumb - address of the thumbnail.
 * @param {string} [image.screen] - address of the screen-sized picture (the original when not given).
 * @param {string} image.src - address of the original.
 * @param {string} image.alt - the text alternative (name and class).
 * @param {number} [image.width] - width of the original in pixels (sizes the layer frame).
 * @param {number} [image.height] - height of the original in pixels.
 */
function show(s, { thumb, screen = "", src, alt, width, height }) {
  s.token += 1;
  const mine = s.token;
  s.shown = true;
  s.size = width > 0 && height > 0 ? { width, height } : null;
  fit(s);
  s.failure.hidden = true;
  s.picture.alt = alt;
  s.picture.classList.add("is-loading");
  s.waiting.hidden = false;
  s.picture.src = thumb;
  s.original = src;
  s.full = !screen || screen === src;
  const first = screen || src;
  const picture = new Image();
  picture.src = first;
  // decoded before the swap: a large picture swapped in on its load alone paints black while it decodes
  picture.decode().then(() => loaded(s, mine, first), () => notLoaded(s, mine, first));
}

/**
 * Take the image away (the list is empty): nothing is left on screen that could be mistaken for the current one.
 * @param {Object} s - the state of the canvas.
 */
function clear(s) {
  s.token += 1;
  s.shown = false;
  s.size = null;
  fit(s);
  s.failure.hidden = true;
  s.waiting.hidden = true;
  s.picture.removeAttribute("src");
  s.picture.alt = "";
}

/**
 * Preload a picture so the next image shows at once, at a low priority: the picture the person looks at, asked at
 * the same time, goes first.
 * @param {string} src - address of the picture.
 */
function preload(src) {
  const next = new Image();
  next.fetchPriority = "low";
  next.src = src;
}

/**
 * Change how the image looks, without touching the file.
 * @param {Object} s - the state of the canvas.
 * @param {{brightness: number, contrast: number, gamma: number}|null} tune - percentages and a gamma (1 is
 *   unchanged), or null to show the image as it is.
 */
function setTune(s, tune) {
  if (tune === null) {
    s.picture.style.filter = "";
    return;
  }
  s.gamma.forEach((func) => func.setAttribute("exponent", String(1 / tune.gamma)));
  s.picture.style.filter = `url(#${s.filterId}) brightness(${tune.brightness / 100}) contrast(${tune.contrast / 100})`;
}
