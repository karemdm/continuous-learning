/**
 * The polygon editor of the Label workspace for the segmentation types (issue #225, docs/UX.md 4.1, design of issue
 * #203 sections 1, 2, 7 and 12). It has the interface of the box editor (`box-editor.js`), so the screen of boxes
 * (`box-screen.js`) drives it the same way: one list of shapes per image, every finished change handed to `onCommit`
 * with the whole new list, the undo history and the saves kept by the screen.
 *
 * Shapes are drawn in an SVG over the image (in pixels of the image, so zoom and pan move them with it); every line
 * is a constant number of screen pixels (`--u` is one screen pixel in pixels of the image). A polygon is its class
 * colour at the fill of the layer (`O`), outlined by a 3 px class line between a black and a white line; the
 * selected one adds a 2 px `--selected-on-canvas` ring in the same black and white sandwich outside it, and its
 * holes get the two-tone hatch `--hatch-hole`. A mask (painted with the brush or imported) is its pixels in the class
 * colour on the canvas layer below the SVG (`mask-layer.js`); it is hit by its pixels, and the selected one gets the
 * same ring around its box. The brush and the eraser (`mask-brush.js`, issue #226) paint the masks; click-to-segment
 * (`mask-sam.js`, issue #227) makes them from clicks and a box.
 *
 * Tools: `polygon` (a click adds a vertex; the first vertex, Enter or a double click closes, Backspace removes the
 * last vertex, Esc cancels; the polygon just closed stays selected with its handles), `select` (a click selects the
 * smallest shape under the pointer, a repeated click or Alt+click goes to the next one under it, a drag moves the
 * polygon) and `pan`. On the selected polygon a vertex is dragged by its 12 px handle (24 px hit area, 44 px on touch),
 * Shift+click picks more vertices, and a click on the hollow handle of an edge adds a vertex there. With `Cut` (`M`)
 * the next polygon becomes a hole of the selected one. A new vertex snaps to a vertex of another shape within 8 px
 * (16 px on touch), or to an edge with "Snap to edges"; Ctrl suspends snapping. Vertices stay on the image. With
 * `brush` and `eraser` the brush takes the pointer.
 * @module components/polygon-editor
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { nextBoxId, TAP_TOUCH_PX, TOUCH_HIT_PX } from "./box-editor.js";
import { clickTarget, pressTarget } from "./box-pick.js";
import { keepChipsInside } from "./chip-fit.js";
import { onColor } from "./class-chip.js";
import { createMaskBrush } from "./mask-brush.js";
import { createMaskLayer } from "./mask-layer.js";
import { createMaskSam } from "./mask-sam.js";
import { bitsExtent, bitsHas, maskChanged } from "./mask-pixels.js";
import {
  MIN_POINTS,
  canCut,
  clampPoint,
  edgeMiddle,
  insideShape,
  moveRings,
  moveVertices,
  nearestEdge,
  nearestVertex,
  ringPath,
  ringsOf,
  screenDistance,
  shapeArea,
  shapesUnder,
  snapPoint,
  withRings,
  withVertex,
} from "./polygon-geometry.js";
import { polygonBits, simplifyOutline, TOLERANCE_DEFAULT, TOLERANCE_MAX, TOLERANCE_STEP } from "./polygon-convert.js";

const SVG = "http://www.w3.org/2000/svg";
const CLICK_PX = 4;
const COARSE = "(pointer: coarse), (max-width: 767px)";
/** The reach of a vertex with a mouse (half of the 24 px hit area); a finger uses half of `TOUCH_HIT_PX`. */
const VERTEX_REACH_PX = 12;
/** How near an edge the pointer shows its handle, screen pixels (16 on touch). */
const EDGE_REACH_PX = 8;
/** The snap radius, screen pixels (`--snap-radius`; 16 on touch). */
export const SNAP_PX = 8;
/** A vertex within this many screen pixels of the border of the image goes on the border. */
export const BORDER_PX = 6;
/** Two clicks this close in time and place are a double click: the second one closes the polygon. */
const DOUBLE_MS = 400;
const DOUBLE_PX = 6;
const MESSAGE_MS = 2500;
const NEW_SHARE = 0.2;
const DUPLICATE_SHIFT = 0.02;
const CHIP_MIN_WIDTH = 48;
const CHIP_MIN_HEIGHT = 24;
const CHIP_ROOM = 22;
const RING_ROOM = 13;
/** The stacked strokes of an outline, in screen pixels: white halo, black line, class colour (each centred). */
const OUTLINE = { white: 7, black: 5, line: 3 };
/** The selected ring: a 2 px `--selected-on-canvas` band between a black line inside and a white line outside. */
const RING = { white: 15, selected: 13, black: 9 };
/** The fill added to a hovered or a selected mask (`--mask-hover-boost`, `--mask-select-boost`), and the opacity of
 * a dimmed one (`--overlay-dim`). */
const HOVER_BOOST = 0.15;
const SELECT_BOOST = 0.2;
const DIM = 0.4;
/** The opacity of the outline of a mask: at rest, dimmed (another shape is hovered), and when hovered or selected it is 1. */
const EDGE_ALPHA = 0.85;
const EDGE_DIM = 0.4;
let editors = 0;  // a number per editor, so the ids of its SVG patterns never meet another one's

/**
 * Make an SVG element.
 * @param {string} name - the tag.
 * @param {Object<string, string|number>} [attributes] - its attributes.
 * @returns {SVGElement} the element.
 */
function svg(name, attributes = {}) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) {
    node.setAttribute(key, String(value));
  }
  return node;
}

/**
 * Give the key of a vertex of a polygon.
 * @param {number} ring - the ring (0 is the outer one).
 * @param {number} index - the vertex.
 * @returns {string} for example `0:3`.
 */
export function vertexKey(ring, index) {
  return `${ring}:${index}`;
}

/**
 * Read a vertex key.
 * @param {string} key - for example `0:3`.
 * @returns {number[]} `[ring, index]`.
 */
export function readVertexKey(key) {
  return key.split(":").map(Number);
}

/**
 * Give the order in which shapes are drawn: the largest first, so a smaller shape lies on top of the one around it.
 * @param {Object[]} items - the shapes.
 * @returns {Object[]} the same shapes, largest first (a tie keeps the order given).
 */
export function shapeDrawOrder(items) {
  return items
    .map((item, order) => ({ item, order }))
    .sort((a, b) => shapeArea(b.item) - shapeArea(a.item) || a.order - b.order)
    .map(({ item }) => item);
}

/**
 * Tell what a click with the polygon tool does to the polygon being drawn.
 * @param {Object} state - what the click meets.
 * @param {number} state.count - the vertices drawn so far.
 * @param {boolean} state.onFirst - the click is on the first vertex.
 * @param {boolean} state.double - the click is the second one of a double click.
 * @returns {"close"|"short"|"add"} close the polygon, say that it needs three points, or add a vertex.
 */
export function polygonClick({ count, onFirst, double }) {
  if (onFirst || double) {
    return count >= MIN_POINTS ? "close" : onFirst ? "short" : "add";
  }
  return "add";
}

/**
 * Create the editor.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.host - the `labels` layer of the canvas.
 * @param {Function} options.onCommit - called with the whole new list of shapes and the kind of change (`add`, `move`,
 *   `point`, `hole`, `delete`, `class`).
 * @param {Function} options.onSelect - called with the id of the selected shape, or null.
 * @param {Function} options.onHover - called with the id of the shape under the pointer, or null.
 * @param {Function} options.currentClass - gives the class a new polygon takes (`{id, name, color}`), or null.
 * @param {Function} options.classOf - gives the class of an id (`{id, name, color}`), or undefined.
 * @param {Function} options.digitOf - gives the shortcut digit (1 to 9) of a class id, or null.
 * @param {Function} options.maskUrl - gives the address of the PNG of a mask from its id.
 * @param {Function} [options.announce] - says a sentence to a screen reader.
 * @param {Object|null} [options.segment=null] - the calls of click-to-segment to the server (`mask-sam.js`), or null.
 * @param {Function} [options.hasRegion] - tells whether the image has a suggested region (click-to-segment offers it).
 * @param {Function} [options.useRegion] - accepts the suggested region and moves to the brush.
 * @param {Function} [options.onNextReady] - called with true when the next image is encoded, false when it is not.
 * @returns {Object} the editor, with the methods of the box editor (`setImage`, `setBoxes`, `boxes`, `select`,
 *   `selected`, `setHover`, `setTool`, `tool`, `setZoom`, `setFill`, `setPeek`, `nudge`, `resizeBy`, `addAtCentre`,
 *   `deleteSelected`, `deleteAll`, `setVisibility`, `duplicate`, `deleteBox`, `setClassOfSelected`, `cancel`, `walk`,
 *   `describe`, `sizeText`, `render`), the ones of polygons (`drawing`, `closeDraft`, `removeLastPoint`,
 *   `walkPoint`, `insertPoint`, `pickedPoints`, `mode`, `setMode`, `toggleMode`, `refresh`), the ones of masks
 *   (`brush`, the brush and the eraser, `sam`, click-to-segment, `segmentImage`, and `maskPng`, the pixels a save sends), plus `hud` (the zone of the hint and
 *   its buttons) and `options`, the elements the screen places.
 */
export function createPolygonEditor({ host, onCommit, onSelect, onHover, currentClass, classOf, digitOf, maskUrl, announce = () => {}, segment = null, hasRegion = () => false, useRegion = () => undefined, onNextReady = () => undefined }) {
  const uid = (editors += 1);
  let shapes = [];
  let hiddenIds = new Set();
  let isolatedClass = null;
  let size = { width: 1, height: 1 };
  let selectedId = null;
  let hoverId = null;
  let tool = "select";
  let mode = "add";
  let snapEdges = false;
  let gesture = null;
  /** The polygon being drawn: `{points, cursor}` (relative vertices and the pointer), or null. */
  let draft = null;
  /** The vertices picked on the selected polygon (`vertexKey`). */
  let picked = new Set();
  let edgeHover = null;
  let snapped = null;
  let lastTap = null;
  let message = null;
  let messageTimer = 0;
  let taken = new Set();
  let fillShare = 0.2;
  const fingers = new Set();

  const hatch = svg("pattern", { id: `poly-hatch-${uid}`, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
  const hatchWhite = svg("rect", { class: "poly-hatch-white", x: 0, y: 0 });
  const hatchBlack = svg("rect", { class: "poly-hatch-black", y: 0 });
  hatch.append(hatchWhite, hatchBlack);
  const defs = svg("defs");
  defs.append(hatch);
  const shapesGroup = svg("g", { class: "poly-shapes" });
  const draftGroup = svg("g", { class: "poly-draft" });
  const drawing = svg("svg", { class: "poly-svg", preserveAspectRatio: "none", "aria-hidden": "true" });
  drawing.append(defs, shapesGroup, draftGroup);
  const chips = el("div", { class: "poly-chips" });
  const handles = el("div", { class: "poly-handles" });
  const swatch = el("span", { class: "poly-swatch", hidden: true, "aria-hidden": "true" });
  const snapMark = el("span", { class: "poly-snap", hidden: true, "aria-hidden": "true" });
  const surface = el("div", { class: "poly-surface", "data-tool": tool }, drawing, chips, handles, snapMark, swatch);
  host.append(surface);

  const hudText = el("span", { class: "poly-hud-text" });
  const hudCount = el("span", { class: "poly-hud-count" });
  const removeButton = el("button", { type: "button", class: "btn btn-secondary btn-sm poly-hud-remove" }, icon("undo"), el("span"));
  const closeButton = el("button", { type: "button", class: "btn btn-primary btn-sm poly-hud-close" }, icon("check"), el("span"));
  const hud = el("div", { class: "poly-hud", hidden: true }, hudText, hudCount, removeButton, closeButton);
  const doneButton = el("button", { type: "button", class: "btn btn-primary btn-sm poly-hud-done" }, icon("check"), el("span"));
  hud.append(doneButton);
  const hint = el("div", { class: "poly-hint" }, hud);  // from 768 px the zone is under the image and keeps its height; on a phone the HUD floats over the image
  removeButton.addEventListener("click", () => removeLastPoint());
  closeButton.addEventListener("click", () => close());
  doneButton.addEventListener("click", () => select(null));  // done with this object: the next stroke starts a new one

  const addButton = el("button", { type: "button", class: "segmented-btn poly-mode", "data-mode": "add", "aria-pressed": "true" });
  const cutButton = el("button", { type: "button", class: "segmented-btn poly-mode", "data-mode": "cut", "aria-pressed": "false" });
  const modes = el("div", { class: "segmented poly-modes", role: "group" }, addButton, cutButton);
  const snapBox = el("input", { type: "checkbox", class: "poly-snap-edges" });
  const snapLabel = el("label", { class: "poly-option" }, snapBox, el("span"));
  const convertButton = el("button", { type: "button", class: "btn btn-secondary btn-sm poly-convert", hidden: true });
  const simplifySlider = el("input", { type: "range", class: "poly-simplify-slider", min: "0", max: String(TOLERANCE_MAX), step: String(TOLERANCE_STEP), value: String(TOLERANCE_DEFAULT) });
  const simplifyValue = el("span", { class: "poly-simplify-value" });
  const simplifyLabel = el("label", { class: "poly-field poly-simplify", hidden: true }, el("span", { class: "poly-field-name" }), simplifySlider, simplifyValue);
  const polygonOptions = el("div", { class: "poly-group" }, modes, snapLabel, simplifyLabel, convertButton);
  const layer = createMaskLayer({ host: surface });
  const canvasElement = host.closest(".canvas");
  const brush = createMaskBrush({
    surface,
    layer,
    shapes: () => shapes,
    visible,
    selected: () => shapes.find((shape) => shape.id === selectedId) ?? null,
    currentClass,
    classOf,
    digitOf,
    pixels: (shape) => layer.stored(shape, maskUrl(shape.id)),
    image: () => size,
    scale,
    toImage,
    newId: () => nextBoxId(taken),
    commit: (next, kind, id) => {
      const before = selectedId;
      selectedId = id ?? null;
      picked = new Set();
      commit(next, kind);
      if (selectedId !== before) {
        onSelect(selectedId);
      }
    },
    alpha: () => Math.min(1, fillShare + SELECT_BOOST),
    drawMasks: () => drawMasks(),
    paintHud: () => paintHud(),
    say: (key) => say(key),
    coarse,
  });
  const sam = createMaskSam({
    surface,
    frame: canvasElement,
    layer,
    service: segment,
    shapes: () => shapes,
    visible,
    currentClass,
    classOf,
    pixels: (shape) => layer.stored(shape, maskUrl(shape.id)),
    toImage,
    newId: () => nextBoxId(taken),
    imageSize: () => size,
    commit: (next, kind, id) => {
      const before = selectedId;
      selectedId = id ?? null;
      picked = new Set();
      commit(next, kind);
      if (selectedId !== before) {
        onSelect(selectedId);
      }
    },
    paintHud: () => paintHud(),
    say: (key, params) => say(key, params),
    hasRegion: () => hasRegion(),
    useRegion: () => useRegion(),
    nextReady: (on) => onNextReady(on),
    coarse,
    picture: () => canvasElement?.querySelector(".canvas-img") ?? null,
  });
  const options = el("div", { class: "poly-options" }, polygonOptions, brush.options, sam.options);  // always shown: no jump of the image on a change of tool
  addButton.addEventListener("click", () => setMode("add"));
  cutButton.addEventListener("click", () => setMode("cut"));
  snapBox.addEventListener("change", () => { snapEdges = snapBox.checked; });
  convertButton.addEventListener("click", () => convertToMask());
  simplifySlider.addEventListener("input", () => { simplifyValue.textContent = `${formatNumber(Number(simplifySlider.value))} px`; });
  simplifySlider.addEventListener("change", () => simplifySelected(Number(simplifySlider.value)));  // one undo step per release

  /**
   * Give the size of the image on screen (zoom included).
   * @returns {{width: number, height: number}} pixels.
   */
  function scale() {
    const rect = surface.getBoundingClientRect();
    return { width: Math.max(1, rect.width), height: Math.max(1, rect.height) };
  }

  /**
   * Tell whether a finger is the pointer (bigger reach for vertices, edges and snapping).
   * @returns {boolean} true on a coarse pointer or a phone screen.
   */
  function coarse() {
    return window.matchMedia(COARSE).matches;
  }

  /**
   * Turn a pointer position into relative image coordinates.
   * @param {PointerEvent|MouseEvent} event - the event.
   * @returns {number[]} `[x, y]` (may be outside 0..1).
   */
  function toImage(event) {
    const rect = surface.getBoundingClientRect();
    return [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height];
  }

  /**
   * Place an element at a relative point.
   * @param {HTMLElement} node - the element.
   * @param {number[]} point - `[x, y]`.
   */
  function placeAt(node, [x, y]) {
    node.style.left = `${x * 100}%`;
    node.style.top = `${y * 100}%`;
  }

  /**
   * Give the selected shape when it is a polygon.
   * @returns {Object|null} the polygon, or null.
   */
  function selectedPolygon() {
    const shape = shapes.find((item) => item.id === selectedId);
    return shape?.kind === "polygon" ? shape : null;
  }

  /**
   * Give the shapes that can be seen and clicked.
   * @returns {Object[]} the shapes that are not hidden.
   */
  function visible() {
    return shapes.filter((shape) => !hiddenIds.has(shape.id));
  }

  /**
   * Show a short sentence in the HUD for a moment, and say it.
   * @param {string} key - the text key.
   * @param {Object} [params] - its values.
   */
  function say(key, params = {}) {
    message = { key, params };
    window.clearTimeout(messageTimer);
    messageTimer = window.setTimeout(() => { message = null; paintHud(); }, MESSAGE_MS);
    paintHud();
    announce(t(key, params));
  }

  /**
   * Say what a shape is, for a screen reader, a tooltip and the Shapes list.
   * @param {Object} shape - the polygon or mask.
   * @returns {string} for example "Polygon, class Stain, set by you, 7 points".
   */
  function describe(shape) {
    const item = classOf(shape.class_id);
    const name = item ? item.name : shape.class_id;
    const source = t(`ui.label.source.${shape.source ?? "human"}`);
    if (shape.kind === "polygon") {
      return t("ui.shapes.describe.polygon", { name, source, count: shape.points.length });
    }
    return t("ui.shapes.describe.mask", { name, source, width: formatNumber(Math.round(shape.bbox[2] * size.width)), height: formatNumber(Math.round(shape.bbox[3] * size.height)) });
  }

  /**
   * Give the size of a shape for the Shapes list.
   * @param {Object} shape - the polygon or mask.
   * @returns {string} for example "7 points, 142 × 96 px".
   */
  function sizeText(shape) {
    const box = t("ui.boxes.size", { width: formatNumber(Math.round(shape.bbox[2] * size.width)), height: formatNumber(Math.round(shape.bbox[3] * size.height)) });
    return shape.kind === "polygon" ? t("ui.shapes.size.polygon", { count: shape.points.length, size: box }) : box;
  }

  /**
   * Build the chip of a shape: shortcut digit, class name and source icon, in the class colour.
   * @param {Object} shape - the shape.
   * @param {{id: string, name: string, color: string}|undefined} item - its class.
   * @returns {HTMLElement} the chip.
   */
  function chip(shape, item) {
    const digit = item ? digitOf(item.id) : null;
    const color = item ? item.color : "#808080";
    return el(
      "span",
      { class: "box-chip", style: `--c: ${color}; --on-c: ${onColor(color)}`, title: item ? item.name : shape.class_id },
      digit === null ? null : el("span", { class: "box-chip-digit", text: String(digit) }),
      el("span", { class: "box-chip-name", text: item ? item.name : shape.class_id }),
      el("span", { class: "box-chip-source" }, icon(shape.source === "human" ? "person" : shape.source === "corrected" ? "edit" : "check")),
    );
  }

  /**
   * Draw the lines of a path: the selected ring when asked, the fill, then the white, black and class lines.
   * @param {SVGElement} group - the group of the shape.
   * @param {string} d - the path data.
   * @param {boolean} ring - draw the selected ring too.
   */
  function outline(group, d, ring) {
    if (ring) {
      group.append(svg("path", { class: "poly-ring-white", d }), svg("path", { class: "poly-ring-selected", d }), svg("path", { class: "poly-ring-black", d }));
    }
    group.append(svg("path", { class: "poly-fill", d, "fill-rule": "evenodd" }), svg("path", { class: "poly-white", d }), svg("path", { class: "poly-black", d }), svg("path", { class: "poly-line", d }));
  }

  /**
   * Draw one shape.
   * @param {Object} shape - the polygon or mask.
   * @returns {SVGElement} its group.
   */
  function drawShape(shape) {
    const item = classOf(shape.class_id);
    const selected = shape.id === selectedId;
    const hovered = shape.id === hoverId;
    const group = svg("g", { class: "poly-shape", "data-shape": shape.id, style: `--c: ${item ? item.color : "#808080"}` });
    group.classList.toggle("is-selected", selected);
    group.classList.toggle("is-hovered", hovered);
    const apart = isolatedClass !== null && shape.class_id !== isolatedClass;
    group.classList.toggle("is-dimmed", (hoverId !== null && !hovered && !selected) || (apart && !selected && !hovered));
    if (shape.kind === "polygon") {
      outline(group, ringsOf(shape).map((ring) => ringPath(ring, size)).join(""), selected);
      if (selected) {
        for (const hole of shape.holes ?? []) {
          group.append(svg("path", { class: "poly-hole", d: ringPath(hole, size), style: `fill: url(#poly-hatch-${uid})` }));
        }
      }
      return group;
    }
    if (selected || hovered) {  // the pixels are on the mask layer; the SVG has the lines around the box
      const [x, y, w, h] = shape.bbox;
      const box = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
      const d = ringPath(box, size);
      group.append(svg("path", { class: "poly-white", d }), svg("path", { class: "poly-black", d }), svg("path", { class: "poly-line", d }));
      if (selected) {
        group.prepend(svg("path", { class: "poly-ring-white", d }), svg("path", { class: "poly-ring-selected", d }), svg("path", { class: "poly-ring-black", d }));
      }
    }
    return group;
  }

  /**
   * Draw the shapes, keeping lines a constant number of screen pixels.
   */
  function drawShapes() {
    const shown = scale();
    const unit = size.width / shown.width;
    drawing.setAttribute("viewBox", `0 0 ${size.width} ${size.height}`);
    drawing.style.setProperty("--u", String(unit));
    hatch.setAttribute("width", String(6 * unit));
    hatch.setAttribute("height", String(6 * unit));
    for (const rect of [hatchWhite, hatchBlack]) {
      rect.setAttribute("width", String(1.5 * unit));
      rect.setAttribute("height", String(6 * unit));
    }
    hatchBlack.setAttribute("x", String(1.5 * unit));
    shapesGroup.replaceChildren(...shapeDrawOrder(visible()).map(drawShape));
    drawMasks();
  }

  /**
   * Draw the masks on their layer: the class colour at the fill of the layer, more when hovered or selected, less
   * when dimmed; the mask a stroke is painting is on the stroke canvas instead.
   */
  function drawMasks() {
    const hide = brush.hidden();
    const items = [];
    for (const shape of shapeDrawOrder(visible())) {
      if (shape.kind !== "mask" || shape.id === hide) {
        continue;
      }
      const bits = layer.stored(shape, maskUrl(shape.id));
      if (!bits) {
        continue;
      }
      const selected = shape.id === selectedId;
      const hovered = shape.id === hoverId;
      const apart = isolatedClass !== null && shape.class_id !== isolatedClass;
      const dimmed = (hoverId !== null && !hovered && !selected) || (apart && !selected && !hovered);
      const alpha = (fillShare + (selected ? SELECT_BOOST : hovered ? HOVER_BOOST : 0)) * (dimmed ? DIM : 1);
      const edge = dimmed ? EDGE_DIM : selected || hovered ? 1 : EDGE_ALPHA;
      items.push({ bits, color: classOf(shape.class_id)?.color ?? "#808080", alpha, edge });
    }
    layer.render(items);
  }

  /**
   * Tell whether a point is on a shape: a mask by its pixels once they are read, a polygon by its rings.
   * @param {Object} shape - the shape.
   * @param {{x: number, y: number}} point - the point, relative.
   * @returns {boolean} true when a click there takes the shape.
   */
  function covers(shape, point) {
    if (shape.kind === "mask") {
      const bits = layer.stored(shape, maskUrl(shape.id));
      if (bits) {
        return bitsHas(bits, point.x * bits.grid.width, point.y * bits.grid.height);
      }
    }
    return insideShape(shape, point);
  }

  /**
   * Draw the chips of the shapes, above their boxes (the selected or hovered one always shows it).
   */
  function drawChips() {
    const shown = scale();
    const anchors = shapeDrawOrder(visible()).map((shape) => {
      const item = classOf(shape.class_id);
      const selected = shape.id === selectedId;
      const hovered = shape.id === hoverId;
      const screenW = shape.bbox[2] * shown.width;
      const screenH = shape.bbox[3] * shown.height;
      const small = screenW < CHIP_MIN_WIDTH || screenH < CHIP_MIN_HEIGHT;
      if (small && !selected && !hovered) {
        return null;
      }
      const anchor = el("div", { class: "poly-anchor" });
      anchor.classList.toggle("is-selected", selected);
      const apart = isolatedClass !== null && shape.class_id !== isolatedClass;
      anchor.classList.toggle("is-dimmed", (hoverId !== null && !hovered && !selected) || (apart && !selected && !hovered));
      const [x, y, w, h] = shape.bbox;
      anchor.style.left = `${x * 100}%`;
      anchor.style.top = `${y * 100}%`;
      anchor.style.width = `${w * 100}%`;
      anchor.style.height = `${h * 100}%`;
      const label = chip(shape, item);
      label.classList.toggle("is-inside", y * shown.height < CHIP_ROOM + (selected ? RING_ROOM : 0));
      anchor.append(label);
      return anchor;
    });
    chips.replaceChildren(...anchors.filter(Boolean));
    keepChipsInside(surface, ".box-chip");
  }

  /**
   * Draw the handles: the vertices of the selected polygon (when nothing is being drawn), the handle of the edge under
   * the pointer, and the vertices of the polygon being drawn.
   */
  function drawHandles() {
    const nodes = [];
    const polygon = selectedPolygon();
    if (draft === null && polygon !== null && tool !== "pan") {
      const rings = ringsOf(polygon);
      const total = rings.reduce((sum, ring) => sum + ring.length, 0);
      let number = 0;
      rings.forEach((ring, ringIndex) => {
        ring.forEach((point, index) => {
          number += 1;
          const node = el("span", { class: "poly-vertex", "data-ring": ringIndex, "data-index": index, title: t("ui.shapes.point", { index: number, total }) });
          node.classList.toggle("is-picked", picked.has(vertexKey(ringIndex, index)));
          placeAt(node, point);
          nodes.push(node);
        });
      });
      if (edgeHover !== null) {
        const node = el("span", { class: "poly-edge", "data-ring": edgeHover.ring, "data-edge": edgeHover.index, title: t("ui.shapes.edge") });
        placeAt(node, edgeHover.point);
        nodes.push(node);
      }
    }
    if (draft !== null) {
      draft.points.forEach((point, index) => {
        const node = el("span", { class: index === 0 ? "poly-vertex is-draft is-first" : "poly-vertex is-draft", "data-draft": index });
        if (index === 0 && draft.points.length >= MIN_POINTS) {
          node.title = t("ui.shapes.close_here");
          node.classList.toggle("is-ready", draft.cursor !== null && screenDistance(draft.cursor, point, scale()) <= reach());
        }
        placeAt(node, point);
        nodes.push(node);
      });
    }
    handles.replaceChildren(...nodes);
  }

  /**
   * Draw the polygon being drawn: its edges, the rubber band to the pointer and the ghost edge back to the first vertex.
   */
  function drawDraft() {
    draftGroup.replaceChildren();
    if (draft === null) {
      return;
    }
    const color = currentClass()?.color ?? "#808080";
    draftGroup.style.setProperty("--c", color);
    const d = ringPath(draft.points, size, false);
    draftGroup.append(svg("path", { class: "poly-white", d }), svg("path", { class: "poly-draft-line", d }));
    if (draft.cursor !== null && draft.points.length > 0) {
      const last = draft.points[draft.points.length - 1];
      const band = ringPath([last, draft.cursor], size, false);
      draftGroup.append(svg("path", { class: "poly-white", d: band }), svg("path", { class: "poly-band", d: band }));
      if (draft.points.length >= 2) {
        draftGroup.append(svg("path", { class: "poly-ghost", d: ringPath([draft.cursor, draft.points[0]], size, false) }));
      }
    }
  }

  /**
   * Write the HUD: what the keys do with the tool now, the number of vertices, and the buttons that close the
   * polygon and remove its last vertex (the ways without a keyboard or a double click).
   */
  function paintHud() {
    const show = tool === "polygon" || brush.active() || sam.active() || (tool === "select" && selectedId !== null);
    hud.hidden = !show;
    if (!show) {
      return;
    }
    if (sam.active()) {
      const now = sam.hud();
      hudText.textContent = message !== null ? t(message.key, message.params) : t(now.key, now.params);
      hud.classList.toggle("is-message", message !== null);
      hudCount.hidden = now.count === "";
      hudCount.textContent = now.count;
      removeButton.hidden = true;
      closeButton.hidden = true;
      doneButton.hidden = true;
      return;
    }
    doneButton.hidden = !brush.active() || selectedId === null;
    if (brush.active()) {
      const now = brush.hud(canvasElement?.matches(":focus-visible") ?? false);  // the keyboard pen: only when the keys brought the focus
      hudText.textContent = message !== null ? t(message.key, message.params) : t(now.key, now.params);
      hud.classList.toggle("is-message", message !== null);
      hudCount.hidden = false;
      hudCount.textContent = now.count;
      removeButton.hidden = true;
      closeButton.hidden = true;
      return;
    }
    let key;
    if (message !== null) {
      key = message.key;
    } else if (draft !== null) {
      key = "ui.shapes.hud.drawing";
    } else if (tool === "polygon") {
      key = mode === "cut" ? "ui.shapes.hud.cut" : "ui.shapes.hud.start";
    } else {
      key = selectedPolygon() ? "ui.shapes.hud.edit" : "ui.shapes.hud.select";
    }
    hudText.textContent = t(key, { name: currentClass()?.name ?? "", ...(message?.params ?? {}) });
    hud.classList.toggle("is-message", message !== null);
    const counting = draft !== null;
    hudCount.hidden = !counting && snapped === null;
    hudCount.textContent = snapped !== null ? t("ui.shapes.snapped") : counting ? t("ui.shapes.points", { count: draft.points.length }) : "";
    removeButton.hidden = !counting;
    closeButton.hidden = !counting;
    closeButton.disabled = counting && draft.points.length < MIN_POINTS;
  }

  /**
   * Show where the pointer snaps (or hide the mark).
   * @param {{point: number[], kind: string}|null} found - the snap, or null.
   */
  function showSnap(found) {
    snapped = found;
    snapMark.hidden = found === null;
    if (found !== null) {
      placeAt(snapMark, found.point);
    }
  }

  /**
   * Draw everything again (after a change of the list, the selection, the hover, the tool or the zoom).
   */
  function render() {
    drawShapes();
    drawChips();
    drawHandles();
    drawDraft();
    paintHud();
    paintShapeOptions();
  }

  /**
   * Hand a new list to the screen and draw it.
   * @param {Object[]} next - the shapes.
   * @param {string} kind - what changed.
   */
  function commit(next, kind) {
    const before = new Map(shapes.map((shape) => [shape.id, shape]));
    // a polygon the person edited no longer follows the outline traced from its mask: Simplify goes
    shapes = next.map((shape) => (shape.outline && kind !== "simplify" && before.has(shape.id) && before.get(shape.id).points !== shape.points ? { ...shape, outline: undefined } : shape));
    for (const shape of shapes) {
      taken.add(shape.id);
    }
    render();
    onCommit(shapes.map(copy), kind);
  }

  /**
   * Copy a shape so the screen and the editor never share arrays.
   * @param {Object} shape - the shape.
   * @returns {Object} a deep copy of its coordinates.
   */
  function copy(shape) {
    const out = { ...shape, bbox: [...shape.bbox] };
    if (shape.kind === "polygon") {
      out.points = shape.points.map((point) => [...point]);
      out.holes = (shape.holes ?? []).map((ring) => ring.map((point) => [...point]));
    }
    return out;
  }

  /**
   * Select a shape (or none) and tell the screen.
   * @param {string|null} id - the shape id.
   */
  function select(id) {
    const next = shapes.some((shape) => shape.id === id) ? id : null;
    if (next !== selectedId) {
      picked = new Set();
      edgeHover = null;
    }
    selectedId = next;
    render();
    onSelect(selectedId);
  }

  /**
   * Give the reach of a vertex: half of its hit area.
   * @returns {number} screen pixels.
   */
  function reach() {
    return coarse() ? TOUCH_HIT_PX / 2 : VERTEX_REACH_PX;
  }

  /**
   * Put a vertex where it goes: snapped to another shape (unless Ctrl is held) and kept on the image.
   * @param {number[]} point - the pointer.
   * @param {boolean} free - Ctrl or Command is held: no snapping.
   * @param {string|null} [skip] - the id of a shape not to snap to (the one being edited).
   * @returns {number[]} the vertex.
   */
  function place(point, free, skip = null) {
    const shown = scale();
    const found = free ? null : snapPoint(point, visible().filter((shape) => shape.kind === "polygon" && shape.id !== skip), shown, coarse() ? 2 * SNAP_PX : SNAP_PX, snapEdges);
    showSnap(found);
    return clampPoint(found ? found.point : point, shown, BORDER_PX);
  }

  /**
   * Close the polygon being drawn: add it, or cut it out of the selected polygon with `Cut`.
   */
  function close() {
    if (draft === null) {
      return;
    }
    if (draft.points.length < MIN_POINTS) {
      say("ui.shapes.needs_three");
      return;
    }
    const ring = draft.points;
    if (mode === "cut") {
      const target = selectedPolygon();
      if (target === null) {
        say("ui.shapes.cut.no_target");
        return;
      }
      if (!canCut(target, ring)) {
        say("ui.shapes.cut.outside");
        return;
      }
      draft = null;
      showSnap(null);
      setMode("add");
      commit(shapes.map((shape) => (shape.id === target.id ? withRings(shape, [...ringsOf(shape), ring]) : shape)), "hole");
      return;
    }
    const item = currentClass();
    if (!item) {
      return;
    }
    draft = null;
    showSnap(null);
    const polygon = withRings({ id: nextBoxId(taken), kind: "polygon", class_id: item.id, source: "human" }, [ring]);
    selectedId = polygon.id;
    picked = new Set();
    commit([...shapes, polygon], "add");
    onSelect(selectedId);
  }

  /**
   * Remove the last vertex of the polygon being drawn (the polygon goes away with its last vertex).
   * @returns {boolean} true when a polygon was being drawn.
   */
  function removeLastPoint() {
    if (draft === null) {
      return false;
    }
    draft.points.pop();
    if (draft.points.length === 0) {
      draft = null;
    }
    render();
    return true;
  }

  /**
   * Add a vertex to the polygon being drawn (or start one), or close it when the click is on the first vertex or the
   * second one of a double click.
   * @param {number[]} point - the click, relative.
   * @param {PointerEvent} event - the click.
   */
  function tap(point, event) {
    const shown = scale();
    const at = { time: event.timeStamp, x: event.clientX, y: event.clientY };
    const double = lastTap !== null && at.time - lastTap.time < DOUBLE_MS && Math.hypot(at.x - lastTap.x, at.y - lastTap.y) < DOUBLE_PX;
    lastTap = double ? null : at;
    const count = draft?.points.length ?? 0;
    const onFirst = count > 0 && screenDistance(point, draft.points[0], shown) <= reach();
    const action = polygonClick({ count, onFirst, double });
    if (action === "close") {
      close();
      return;
    }
    if (action === "short") {
      say("ui.shapes.needs_three");
      return;
    }
    if (draft === null) {
      if (mode === "cut" && !startCut(point)) {
        return;
      }
      draft = { points: [], cursor: null };
      edgeHover = null;
    }
    draft.points.push(place(point, event.ctrlKey || event.metaKey));
    draft.cursor = draft.points[draft.points.length - 1];
    drawHandles();
    drawDraft();
    paintHud();
  }

  /**
   * Check, before a cut starts, that it has a polygon to cut: the selected one when the first point is on it, else the
   * polygon under the first point (it becomes the selected one). Otherwise the HUD says why and nothing is drawn.
   * @param {number[]} point - the first point of the hole, relative.
   * @returns {boolean} true when the hole can be drawn.
   */
  function startCut(point) {
    const at = { x: point[0], y: point[1] };
    const selected = selectedPolygon();
    if (selected !== null && insideShape(selected, at)) {
      return true;
    }
    const [id = null] = shapesUnder(visible().filter((shape) => shape.kind === "polygon"), at);
    if (id === null) {
      say(selected === null ? "ui.shapes.cut.no_target" : "ui.shapes.cut.outside");
      return false;
    }
    select(id);
    return true;
  }

  /**
   * Find the edge of the selected polygon under the pointer, away from its vertices.
   * @param {number[]} point - the pointer, relative.
   * @returns {{ring: number, index: number, point: number[]}|null} the edge and the nearest point on it.
   */
  function edgeAt(point) {
    const polygon = selectedPolygon();
    if (polygon === null) {
      return null;
    }
    const shown = scale();
    const limit = coarse() ? 2 * EDGE_REACH_PX : EDGE_REACH_PX;
    let best = null;
    ringsOf(polygon).forEach((ring, ringIndex) => {
      const vertex = nearestVertex(ring, point, shown);
      if (vertex !== null && vertex.distance <= reach()) {
        best = { blocked: true };
      }
      const edge = nearestEdge(ring, point, shown);
      if (edge !== null && edge.distance <= limit && best?.blocked !== true && (best === null || edge.distance < best.distance)) {
        best = { ring: ringIndex, index: edge.index, point: edge.point, distance: edge.distance };
      }
    });
    return best === null || best.blocked ? null : { ring: best.ring, index: best.index, point: best.point };
  }

  /**
   * Find the vertex of the selected polygon a finger meant: the nearest one within reach.
   * @param {number[]} point - the finger, relative.
   * @returns {{ring: number, index: number}|null} the vertex, or null.
   */
  function vertexAt(point) {
    const polygon = selectedPolygon();
    if (polygon === null) {
      return null;
    }
    const shown = scale();
    let best = null;
    ringsOf(polygon).forEach((ring, ringIndex) => {
      const vertex = nearestVertex(ring, point, shown);
      if (vertex !== null && vertex.distance <= reach() && (best === null || vertex.distance < best.distance)) {
        best = { ring: ringIndex, index: vertex.index, distance: vertex.distance };
      }
    });
    return best;
  }

  /**
   * Start dragging vertices of the selected polygon.
   * @param {PointerEvent} event - the press.
   * @param {number[]} point - the press, relative.
   * @param {string} key - the vertex pressed.
   * @param {Object[]} [list] - the shapes to start from (after a vertex was added on an edge).
   */
  function startVertexDrag(event, point, key, list = shapes) {
    const polygon = list.find((shape) => shape.id === selectedId);
    if (!picked.has(key) && !event.shiftKey) {
      picked = new Set([key]);
    }
    gesture = { kind: "vertex", key, shift: event.shiftKey, wasPicked: picked.has(key), touch: event.pointerType === "touch", start: point, startX: event.clientX, startY: event.clientY, origin: ringsOf(polygon).map((ring) => ring.map((vertex) => [...vertex])), base: list, rings: null };
    picked.add(key);
    drawHandles();
  }

  surface.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || tool === "pan" || brush.active() || sam.active()) {
      return;  // the brush, the eraser and click-to-segment have their own listeners
    }
    if (event.pointerType === "touch") {
      if (event.isPrimary) {
        fingers.clear();
      }
      fingers.add(event.pointerId);
      if (fingers.size > 1) {
        gesture = null;  // two fingers pinch and pan: nothing is drawn or moved
        render();
        return;
      }
    }
    const point = toImage(event);
    const touch = event.pointerType === "touch";
    if (draft === null && selectedPolygon() !== null) {
      const handle = event.target.closest?.(".poly-vertex:not(.is-draft)");
      const vertex = handle ? { ring: Number(handle.dataset.ring), index: Number(handle.dataset.index) } : touch ? vertexAt(point) : null;
      if (vertex) {
        event.stopPropagation();
        surface.setPointerCapture(event.pointerId);
        startVertexDrag(event, point, vertexKey(vertex.ring, vertex.index));
        return;
      }
      const edge = event.target.closest?.(".poly-edge") ? edgeHover : touch ? edgeAt(point) : null;
      if (edge) {
        event.stopPropagation();
        surface.setPointerCapture(event.pointerId);
        const polygon = selectedPolygon();
        const rings = ringsOf(polygon).map((ring, index) => (index === edge.ring ? withVertex(ring, edge.index, edge.point) : ring));
        const list = shapes.map((shape) => (shape.id === polygon.id ? withRings(shape, rings) : shape));
        picked = new Set();
        edgeHover = null;
        startVertexDrag(event, edge.point, vertexKey(edge.ring, edge.index + 1), list);
        gesture.inserted = true;
        return;
      }
    }
    if (tool === "polygon") {
      event.stopPropagation();
      surface.setPointerCapture(event.pointerId);
      gesture = { kind: "tap", touch, start: point, startX: event.clientX, startY: event.clientY };
      return;
    }
    const under = shapesUnder(visible(), { x: point[0], y: point[1] }, covers);
    const target = event.altKey ? clickTarget(under, selectedId) : pressTarget(under, selectedId);
    if (target !== null) {
      event.stopPropagation();
      surface.setPointerCapture(event.pointerId);
      const before = selectedId;
      if (target !== selectedId) {
        select(target);
      }
      const shape = shapes.find((item) => item.id === target);
      gesture = { kind: "move", under, before, alt: event.altKey, touch, start: point, startX: event.clientX, startY: event.clientY, polygon: shape.kind === "polygon", rings: null };
      return;
    }
    if (selectedId !== null) {
      select(null);  // a click on empty space deselects; the canvas may still pan when zoomed
    }
  });

  surface.addEventListener("pointermove", (event) => {
    if (brush.active() || sam.active()) {
      return;
    }
    const point = toImage(event);
    if (gesture === null) {
      if (event.pointerType === "touch") {
        return;  // a finger does not hover
      }
      if (tool === "polygon") {
        swatch.hidden = false;
        swatch.style.setProperty("--c", currentClass()?.color ?? "#808080");
        placeAt(swatch, point);
      }
      if (draft !== null) {
        draft.cursor = place(point, event.ctrlKey || event.metaKey);
        drawDraft();
        drawHandles();
        paintHud();
        return;
      }
      const edge = tool === "pan" ? null : edgeAt(point);
      if (JSON.stringify(edge) !== JSON.stringify(edgeHover)) {
        edgeHover = edge;
        drawHandles();
      }
      if (tool === "select") {
        const [id = null] = shapesUnder(visible(), { x: point[0], y: point[1] }, covers);
        if (id !== hoverId) {
          hoverId = id;
          drawShapes();
          drawChips();
          onHover(id);
        }
      }
      return;
    }
    const moved = Math.hypot(event.clientX - gesture.startX, event.clientY - gesture.startY) >= (gesture.touch ? TAP_TOUCH_PX : CLICK_PX);
    if (!moved || gesture.kind === "tap") {
      return;
    }
    if (gesture.kind === "vertex") {
      const [ringIndex, index] = readVertexKey(gesture.key);
      let rings;
      if (picked.size <= 1) {
        const to = place(point, event.ctrlKey || event.metaKey, selectedId);
        rings = gesture.origin.map((ring, at) => (at === ringIndex ? ring.map((vertex, i) => (i === index ? to : vertex)) : ring));
      } else {
        const dx = point[0] - gesture.start[0];
        const dy = point[1] - gesture.start[1];
        rings = gesture.origin.map((ring, at) => moveVertices(ring, [...picked].map(readVertexKey).filter(([r]) => r === at).map(([, i]) => i), dx, dy));
      }
      gesture.rings = rings;
      shapes = gesture.base.map((shape) => (shape.id === selectedId ? withRings(shape, rings) : shape));
      drawShapes();
      drawHandles();
      paintHud();
    } else if (gesture.kind === "move" && gesture.polygon) {
      const shape = shapes.find((item) => item.id === selectedId);
      gesture.origin ??= ringsOf(shape).map((ring) => ring.map((vertex) => [...vertex]));
      gesture.base ??= shapes;
      gesture.rings = moveRings(gesture.origin, point[0] - gesture.start[0], point[1] - gesture.start[1]);
      shapes = gesture.base.map((item) => (item.id === selectedId ? withRings(item, gesture.rings) : item));
      drawShapes();
      drawChips();
      drawHandles();
    }
  });

  const finish = (event) => {
    fingers.delete(event.pointerId);
    if (gesture === null) {
      return;
    }
    const done = gesture;
    gesture = null;
    const cancelled = event.type === "pointercancel";
    const moved = Math.hypot(event.clientX - done.startX, event.clientY - done.startY) >= (done.touch ? TAP_TOUCH_PX : CLICK_PX);
    if (done.kind === "tap") {
      if (!cancelled && !(done.touch && moved)) {
        tap(done.start, event);
      }
      return;
    }
    showSnap(null);
    if (done.kind === "vertex") {
      if (cancelled || done.rings === null) {
        if (done.inserted && !cancelled) {
          commit(done.base, "point");  // a click on the handle of an edge adds a vertex there
          return;
        }
        if (!cancelled && done.shift && done.wasPicked) {
          picked.delete(done.key);  // Shift+click on a picked vertex lets it go
        }
        shapes = done.base;
        render();
        return;
      }
      commit(shapes, "point");
      return;
    }
    if (!cancelled && !moved) {
      const next = done.alt ? selectedId : clickTarget(done.under, done.before);
      if (next !== null && next !== selectedId) {
        select(next);  // a click on the selected shape goes on to the next shape under the pointer
      }
      return;
    }
    if (cancelled || done.rings == null) {
      if (done.base) {
        shapes = done.base;
      }
      render();
      return;
    }
    commit(shapes, "move");
  };
  surface.addEventListener("pointerup", finish);
  surface.addEventListener("pointercancel", finish);
  surface.addEventListener("pointerleave", () => {
    swatch.hidden = true;
    if (gesture === null && hoverId !== null) {
      hoverId = null;
      drawShapes();
      drawChips();
      onHover(null);
    }
  });
  surface.addEventListener("dblclick", (event) => {
    if (tool === "polygon" || draft !== null) {
      event.stopPropagation();  // a double click while drawing closes the polygon and never zooms
    }
  });

  /**
   * Change between adding polygons and cutting holes (`M`).
   * @param {"add"|"cut"} next - the mode.
   */
  function setMode(next) {
    mode = next;
    addButton.setAttribute("aria-pressed", String(next === "add"));
    cutButton.setAttribute("aria-pressed", String(next === "cut"));
    paintHud();
  }

  /**
   * Write the texts of the HUD and of the option strip (again after a change of the language).
   */
  function refresh() {
    removeButton.querySelector("span").textContent = t("ui.shapes.remove_last");
    closeButton.querySelector("span").textContent = t("ui.shapes.close");
    addButton.textContent = t("ui.shapes.mode.add");
    cutButton.textContent = t("ui.shapes.mode.cut");
    addButton.title = t("ui.shapes.mode.add_hint");
    cutButton.title = t("ui.shapes.mode.cut_hint");
    modes.setAttribute("aria-label", t("ui.shapes.mode"));
    snapLabel.querySelector("span").textContent = t("ui.shapes.snap_edges");
    convertButton.textContent = t("ui.shapes.convert");
    convertButton.title = t("ui.shapes.convert_hint");
    simplifyLabel.querySelector(".poly-field-name").textContent = t("ui.shapes.simplify");
    simplifyLabel.title = t("ui.shapes.simplify_hint");
    options.setAttribute("aria-label", t("ui.shapes.options"));
    doneButton.querySelector("span").textContent = t("ui.brush.done");
    doneButton.title = t("ui.brush.done_hint");
    brush.refresh();
    render();
  }

  /**
   * Give the selected polygon when it came from a mask (it still holds the outline that was traced).
   * @returns {Object|null} the polygon, or null.
   */
  function tracedPolygon() {
    const polygon = selectedPolygon();
    return polygon?.outline ? polygon : null;
  }

  /**
   * Show the options of the selected polygon: Convert to mask, and Simplify when it came from a mask.
   */
  function paintShapeOptions() {
    convertButton.hidden = selectedPolygon() === null;
    const traced = tracedPolygon();
    simplifyLabel.hidden = traced === null;
    simplifySlider.value = String(traced?.tolerance ?? TOLERANCE_DEFAULT);
    simplifyValue.textContent = `${formatNumber(Number(simplifySlider.value))} px`;
  }

  /**
   * Turn the selected polygon into a mask of the same class (one undo step). A suggestion the person confirmed becomes
   * `corrected`, as the server does.
   */
  function convertToMask() {
    const polygon = selectedPolygon();
    if (polygon === null) {
      return;
    }
    const bits = polygonBits(polygon, layer.grid());
    if (bits === null) {
      say("ui.shapes.convert_empty");
      return;
    }
    const source = polygon.source === "confirmed" || polygon.source === "accepted_batch" ? "corrected" : polygon.source;
    const made = { id: polygon.id, kind: "mask", class_id: polygon.class_id, source, bits, ...bitsExtent(bits) };
    picked = new Set();
    commit(shapes.map((shape) => (shape.id === polygon.id ? made : shape)), "convert");
    say("ui.shapes.converted");
  }

  /**
   * Simplify the selected polygon again from the outline that was traced from its mask (one undo step).
   * @param {number} tolerance - the largest distance a vertex may lie from the outline, in pixels.
   */
  function simplifySelected(tolerance) {
    const polygon = tracedPolygon();
    if (polygon === null) {
      return;
    }
    const rings = simplifyOutline(polygon.outline, tolerance, size);
    picked = new Set();
    commit(shapes.map((shape) => (shape.id === polygon.id ? { ...withRings(shape, rings), tolerance } : shape)), "simplify");
    say("ui.shapes.simplified", { vertices: formatNumber(rings[0].length) });
  }

  /**
   * Change the picked vertices of the selected polygon and redraw.
   * @param {Object} polygon - the selected polygon.
   * @param {number[][][]} rings - its new rings.
   * @param {string} kind - what changed.
   */
  function changeRings(polygon, rings, kind) {
    commit(shapes.map((shape) => (shape.id === polygon.id ? withRings(shape, rings) : shape)), kind);
  }

  // the keyboard pen: with the canvas focused the ring shows and the HUD says "Pen down" or "Pen up"
  canvasElement?.addEventListener("focus", () => brush.setFocus(true));
  canvasElement?.addEventListener("blur", () => brush.setFocus(false));
  refresh();
  return {
    hud: hint,
    options,
    /**
     * Give the editor the size of the image (in pixels of the original).
     * @param {number} width - the width.
     * @param {number} height - the height.
     */
    setImage(width, height) {
      size = { width: Math.max(1, width), height: Math.max(1, height) };
      brush.cancel();
      layer.setImage(size.width, size.height);
    },
    /**
     * Show the shapes of an image (after loading it, an undo or a redo); the selection stays when its shape does.
     * @param {Object[]} next - the polygons and masks.
     * @param {Iterable<string>} [seen] - ids used before on this image (new ids never take them again).
     */
    setBoxes(next, seen = []) {
      shapes = next.map(copy);
      taken = new Set([...seen, ...shapes.map((shape) => shape.id)]);
      if (!shapes.some((shape) => shape.id === selectedId)) {
        selectedId = null;
        picked = new Set();
      }
      const polygon = selectedPolygon();
      const sizes = polygon ? ringsOf(polygon).map((ring) => ring.length) : [];
      picked = new Set([...picked].filter((key) => { const [ring, index] = readVertexKey(key); return index < (sizes[ring] ?? 0); }));
      gesture = null;
      draft = null;
      edgeHover = null;
      showSnap(null);
      brush.cancel();
      for (const shape of shapes) {
        if (shape.kind === "mask" && !shape.bits) {
          layer.load(shape, maskUrl(shape.id), drawMasks);  // the stored pixels, read once
        }
      }
      render();
    },
    boxes: () => shapes.map(copy),
    select,
    selected: () => shapes.find((shape) => shape.id === selectedId) ?? null,
    /**
     * Highlight a shape (the Shapes list hovers it) and dim the others.
     * @param {string|null} id - the shape id, or null.
     */
    setHover(id) {
      hoverId = id;
      drawShapes();
      drawChips();
    },
    /**
     * Change the tool; a polygon being drawn is dropped.
     * @param {"select"|"polygon"|"brush"|"eraser"|"pan"} next - the tool.
     */
    setTool(next) {
      if (next !== tool && next !== "pan") {
        draft = null;
      }
      tool = next;
      gesture = null;
      edgeHover = null;
      swatch.hidden = true;
      showSnap(null);
      brush.setTool(next);
      sam.setTool(next);
      polygonOptions.hidden = brush.active() || sam.active();
      surface.dataset.tool = next;
      render();
    },
    tool: () => tool,
    /**
     * Keep the lines a constant number of screen pixels.
     * @param {number} zoom - the zoom of the canvas (1 is "fit").
     */
    setZoom(zoom) {
      host.style.setProperty("--zoom", String(zoom));
      render();
      brush.setZoom();
    },
    /**
     * Set the fill of the shapes.
     * @param {number} percent - 0 to 100.
     */
    setFill(percent) {
      host.style.setProperty("--box-fill", String(percent));
      fillShare = percent / 100;
      drawMasks();
    },
    /**
     * Hide every overlay while H is held, to see the raw pixels.
     * @param {boolean} on - true to hide.
     */
    setPeek(on) {
      host.classList.toggle("is-peek", on);
    },
    /**
     * Move the picked vertices, or the whole selected polygon, by some pixels of the image (arrow keys).
     * @param {number} dx - pixels to the right.
     * @param {number} dy - pixels down.
     * @returns {boolean} true when something moved.
     */
    nudge(dx, dy) {
      const polygon = selectedPolygon();
      if (polygon === null) {
        return false;
      }
      const rx = dx / size.width;
      const ry = dy / size.height;
      if (picked.size > 0) {
        const keys = [...picked].map(readVertexKey);
        changeRings(polygon, ringsOf(polygon).map((ring, at) => moveVertices(ring, keys.filter(([r]) => r === at).map(([, i]) => i), rx, ry)), "point");
      } else {
        changeRings(polygon, moveRings(ringsOf(polygon), rx, ry), "move");
      }
      return true;
    },
    /**
     * Polygons have no corner to resize from (Ctrl and the arrow keys do nothing).
     * @returns {boolean} false.
     */
    resizeBy: () => false,
    /**
     * Add a square polygon of the current class in the middle of what is on screen (the keyboard way to draw; its
     * vertices are then moved with `,`, `.` and the arrows).
     * @param {{x: number, y: number, w: number, h: number}} view - the visible part of the image, relative.
     */
    addAtCentre(view) {
      const item = currentClass();
      if (!item) {
        return;
      }
      const w = view.w * NEW_SHARE;
      const h = view.h * NEW_SHARE;
      const x = view.x + (view.w - w) / 2;
      const y = view.y + (view.h - h) / 2;
      const polygon = withRings({ id: nextBoxId(taken), kind: "polygon", class_id: item.id, source: "human" }, [[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]);
      draft = null;
      selectedId = polygon.id;
      picked = new Set();
      commit([...shapes, polygon], "add");
      onSelect(selectedId);
    },
    /**
     * Delete the picked vertices of the selected polygon (a hole goes away with its third vertex; the outer ring
     * keeps three), or else the selected shape.
     * @returns {boolean} true when the key was used.
     */
    deleteSelected() {
      if (selectedId === null) {
        return false;
      }
      const polygon = selectedPolygon();
      if (polygon !== null && picked.size > 0) {
        const keys = [...picked].map(readVertexKey);
        const rings = [];
        let short = false;
        ringsOf(polygon).forEach((ring, at) => {
          const gone = new Set(keys.filter(([r]) => r === at).map(([, i]) => i));
          const kept = ring.filter((_, index) => !gone.has(index));
          if (gone.size > 0 && kept.length < MIN_POINTS) {
            if (at === 0) {
              short = true;
              rings.push(ring);
            }
            return;  // a hole with fewer than three vertices is gone
          }
          rings.push(kept);
        });
        if (short) {
          say("ui.shapes.needs_three");
          return true;
        }
        picked = new Set();
        changeRings(polygon, rings, "point");
        return true;
      }
      const id = selectedId;
      selectedId = null;
      picked = new Set();
      commit(shapes.filter((shape) => shape.id !== id), "delete");
      onSelect(null);
      return true;
    },
    /**
     * Hide shapes (the eye of the Shapes list: not drawn, not hit-tested) and dim the shapes of the other classes.
     * @param {Set<string>} ids - the ids of the shapes to hide.
     * @param {string|null} classId - the class shown alone (the others are dimmed), or null.
     */
    setVisibility(ids, classId) {
      hiddenIds = ids;
      isolatedClass = classId;
      render();
    },
    /**
     * Add a copy of a polygon, a little to the right and down, and select it (a mask is not copied here).
     * @param {string} id - the id of the shape to copy.
     * @returns {boolean} true when the shape was copied.
     */
    duplicate(id) {
      const shape = shapes.find((item) => item.id === id);
      if (!shape || shape.kind !== "polygon") {
        return false;
      }
      const made = withRings({ ...shape, id: nextBoxId(taken), source: "human" }, moveRings(ringsOf(shape), DUPLICATE_SHIFT, DUPLICATE_SHIFT));
      selectedId = made.id;
      picked = new Set();
      commit([...shapes, made], "add");
      onSelect(made.id);
      return true;
    },
    /**
     * Delete every shape of the image (one undoable change).
     * @returns {boolean} true when there was a shape to delete.
     */
    deleteAll() {
      if (shapes.length === 0) {
        return false;
      }
      selectedId = null;
      picked = new Set();
      onSelect(null);
      commit([], "delete");
      return true;
    },
    /**
     * Delete one shape (the Shapes list).
     * @param {string} id - the shape id.
     */
    deleteBox(id) {
      if (selectedId === id) {
        selectedId = null;
        picked = new Set();
        onSelect(null);
      }
      commit(shapes.filter((shape) => shape.id !== id), "delete");
    },
    /**
     * Give the selected shape another class.
     * @param {string} classId - the class id.
     * @returns {boolean} true when a shape changed.
     */
    setClassOfSelected(classId) {
      if (brush.painting()) {
        return false;  // a digit during a stroke waits: one stroke is never split in two classes
      }
      const name = classOf(classId)?.name ?? "";
      if (sam.active()) {
        // click-to-segment: a digit chooses the class of the next mask, never the class of a mask already kept
        if (selectedId !== null) {
          select(null);
        }
        say("ui.sam.class", { name });
        sam.refresh();
        return false;
      }
      const shape = shapes.find((item) => item.id === selectedId);
      if (!shape || shape.class_id === classId) {
        if (draft !== null) {
          drawDraft();
        }
        if (brush.active()) {
          say("ui.brush.class.brush", { name });
        }
        paintHud();
        return false;
      }
      commit(shapes.map((item) => (item.id === shape.id ? { ...item, class_id: classId } : item)), "class");
      if (brush.active()) {
        say(shape.kind === "mask" ? "ui.brush.class.selected" : "ui.brush.class.brush", { name });
      }
      return true;
    },
    /**
     * Stop what is going on (Esc): a drag, the polygon being drawn, then the picked vertices.
     * @returns {boolean} true when there was something to stop.
     */
    cancel() {
      if (sam.escape() || brush.escape()) {
        return true;
      }
      if (gesture !== null) {
        if (gesture.base) {
          shapes = gesture.base;
        }
        gesture = null;
        showSnap(null);
        render();
        return true;
      }
      if (draft !== null) {
        draft = null;
        showSnap(null);
        render();
        return true;
      }
      if (picked.size > 0) {
        picked = new Set();
        render();
        return true;
      }
      return false;
    },
    /**
     * Select the next or the previous shape (Tab and Shift+Tab).
     * @param {number} step - 1 or -1.
     * @returns {Object|null} the shape now selected.
     */
    walk(step) {
      if (shapes.length === 0) {
        return null;
      }
      const index = shapes.findIndex((shape) => shape.id === selectedId);
      const next = index === -1 ? (step > 0 ? 0 : shapes.length - 1) : (index + step + shapes.length) % shapes.length;
      select(shapes[next].id);
      return shapes[next];
    },
    /**
     * Tell whether a polygon is being drawn.
     * @returns {boolean} true while drawing.
     */
    drawing: () => draft !== null,
    /**
     * Close the polygon being drawn (Enter).
     * @returns {boolean} true when a polygon was being drawn (closed, or the HUD says why not).
     */
    closeDraft() {
      if (draft === null) {
        return false;
      }
      close();
      return true;
    },
    removeLastPoint,
    /**
     * Pick the next or the previous vertex of the selected polygon (`.` and `,`), round all its rings.
     * @param {number} step - 1 or -1.
     * @returns {{index: number, total: number}|null} the vertex now picked (1-based) and the number of vertices, or
     *   null when no polygon is selected.
     */
    walkPoint(step) {
      const polygon = selectedPolygon();
      if (polygon === null) {
        return null;
      }
      const keys = ringsOf(polygon).flatMap((ring, at) => ring.map((_, index) => vertexKey(at, index)));
      const last = [...picked].pop();
      const now = last === undefined ? (step > 0 ? 0 : keys.length - 1) : (keys.indexOf(last) + step + keys.length) % keys.length;
      picked = new Set([keys[now]]);
      drawHandles();
      paintHud();
      return { index: now + 1, total: keys.length };
    },
    /**
     * Add a vertex in the middle of the edge after the picked vertex and pick it (Enter: the keyboard way to add a
     * vertex).
     * @returns {boolean} true when a vertex was added.
     */
    insertPoint() {
      const polygon = selectedPolygon();
      if (polygon === null || picked.size !== 1) {
        return false;
      }
      const [ringIndex, index] = readVertexKey([...picked][0]);
      const rings = ringsOf(polygon).map((ring, at) => (at === ringIndex ? withVertex(ring, index, edgeMiddle(ring, index)) : ring));
      picked = new Set([vertexKey(ringIndex, index + 1)]);
      changeRings(polygon, rings, "point");
      return true;
    },
    /**
     * Tell how many vertices of the selected polygon are picked.
     * @returns {number} the number (0 when none).
     */
    pickedPoints: () => picked.size,
    mode: () => mode,
    setMode,
    /**
     * Switch between Add and Cut (`M`).
     * @returns {"add"|"cut"} the mode now.
     */
    toggleMode() {
      setMode(mode === "add" ? "cut" : "add");
      return mode;
    },
    refresh,
    describe,
    sizeText,
    render,
    brush,
    sam,
    /**
     * Give click-to-segment the image on screen and the next one (it prepares them).
     * @param {string|null} id - the image.
     * @param {string|null} next - the next image, or null.
     */
    segmentImage: (id, next) => sam.setImage(id, next),
    /**
     * Draw the option strip of click-to-segment again (the suggestions of the image changed).
     */
    refreshSegment: () => sam.refresh(),
    /**
     * Give the PNG a save sends for a mask: none when its pixels are the stored ones.
     * @param {Object} item - the mask as saved now.
     * @param {Object|null} before - the same mask at the last save, or null when it is new.
     * @param {string} url - the address of its stored PNG (its image may no longer be on screen).
     * @returns {Promise<string|null>} the PNG in base64, or null.
     */
    async maskPng(item, before, url) {
      if (!maskChanged(item, before)) {
        return null;
      }
      const bits = await layer.pixelsOf(item, url);
      return bits ? layer.encode(bits) : null;
    },
  };
}
