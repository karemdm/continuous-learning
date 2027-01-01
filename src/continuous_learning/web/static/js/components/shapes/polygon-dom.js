/**
 * The elements of a polygon editor: the SVG over the image, the HUD, the options of the polygon tool, and the layer,
 * brush and click-to-segment that share its surface.
 * @module components/shapes/polygon-dom
 */

import { el, svg } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { icon } from "../../shell/icons.js";
import { nextBoxId } from "../boxes/box-editor.js";
import { mergeSelected, splitSelected } from "./mask-actions.js";
import { createMaskBrush } from "./mask-brush.js";
import { openCleanUp } from "./mask-clean.js";
import { createMaskLayer } from "./mask-layer.js";
import { createMaskSam } from "./mask-sam.js";
import { SELECT_BOOST } from "./polygon-config.js";
import { TOLERANCE_DEFAULT, TOLERANCE_MAX, TOLERANCE_STEP } from "./polygon-convert.js";
import {
  close,
  commitSelecting,
  convertToMask,
  offerConvert,
  removeLastPoint,
  select,
  setMode,
  simplifySelected,
} from "./polygon-edit.js";
import { coarse, say, scale, toImage, visible } from "./polygon-query.js";
import { drawMasks, paintHud } from "./polygon-view.js";

/**
 * Build the SVG over the image (its patterns, groups and chips) and put the surface in the `labels` layer.
 * @param {Object} s - the state of the editor.
 */
export function buildSurface(s) {
  s.hatch = svg("pattern", { id: `poly-hatch-${s.uid}`, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
  s.hatchWhite = svg("rect", { class: "poly-hatch-white", x: 0, y: 0 });
  s.hatchBlack = svg("rect", { class: "poly-hatch-black", y: 0 });
  s.hatch.append(s.hatchWhite, s.hatchBlack);
  s.defs = svg("defs");
  s.defs.append(s.hatch);
  s.shapesGroup = svg("g", { class: "poly-shapes" });
  s.draftGroup = svg("g", { class: "poly-draft" });
  s.drawing = svg("svg", { class: "poly-svg", preserveAspectRatio: "none", "aria-hidden": "true" });
  s.drawing.append(s.defs, s.shapesGroup, s.draftGroup);
  s.chips = el("div", { class: "poly-chips" });
  s.handles = el("div", { class: "poly-handles" });
  s.swatch = el("span", { class: "poly-swatch", hidden: true, "aria-hidden": "true" });
  s.areaMark = el("span", { class: "poly-area", hidden: true, "aria-hidden": "true" });  // Shift and a drag on empty space
  s.snapMark = el("span", { class: "poly-snap", hidden: true, "aria-hidden": "true" });
  s.surface = el("div", { class: "poly-surface", "data-tool": s.tool }, s.drawing, s.chips, s.handles, s.snapMark, s.swatch, s.areaMark);
  s.host.append(s.surface);
}

/**
 * Build the HUD (the hint of what the keys do, the count of vertices and the buttons that close the polygon, remove its
 * last vertex or finish the object) and wire its buttons.
 * @param {Object} s - the state of the editor.
 */
export function buildHud(s) {
  s.hudText = el("span", { class: "poly-hud-text" });
  s.hudCount = el("span", { class: "poly-hud-count" });
  s.removeButton = el("button", { type: "button", class: "btn btn-secondary btn-sm poly-hud-remove" }, icon("undo"), el("span"));
  s.closeButton = el("button", { type: "button", class: "btn btn-primary btn-sm poly-hud-close" }, icon("check"), el("span"));
  s.hud = el("div", { class: "poly-hud", hidden: true }, s.hudText, s.hudCount, s.removeButton, s.closeButton);
  s.doneButton = el("button", { type: "button", class: "btn btn-primary btn-sm poly-hud-done" }, icon("check"), el("span"));
  s.hud.append(s.doneButton);
  s.hint = el("div", { class: "poly-hint" }, s.hud);  // from 768 px the zone is under the image and keeps its height; on a phone the HUD floats over the image
  s.removeButton.addEventListener("click", () => removeLastPoint(s));
  s.closeButton.addEventListener("click", () => close(s));
  s.doneButton.addEventListener("click", () => select(s, null));  // done with this object: the next stroke starts a new one
}

/**
 * Build the options of the polygon tool: Add and Cut, snapping to edges, Convert to mask and Simplify.
 * @param {Object} s - the state of the editor.
 */
export function buildPolygonOptions(s) {
  s.addButton = el("button", { type: "button", class: "segmented-btn poly-mode", "data-mode": "add", "aria-pressed": "true" });
  s.cutButton = el("button", { type: "button", class: "segmented-btn poly-mode", "data-mode": "cut", "aria-pressed": "false" });
  s.modes = el("div", { class: "segmented poly-modes", role: "group" }, s.addButton, s.cutButton);
  s.snapBox = el("input", { type: "checkbox", class: "poly-snap-edges" });
  s.snapLabel = el("label", { class: "poly-option" }, s.snapBox, el("span"));
  s.convertButton = el("button", { type: "button", class: "btn btn-secondary btn-sm poly-convert", hidden: true });
  s.mergeButton = el("button", { type: "button", class: "btn btn-secondary btn-sm poly-merge", hidden: true });
  s.splitButton = el("button", { type: "button", class: "btn btn-secondary btn-sm poly-split", hidden: true });
  s.cleanButton = el("button", { type: "button", class: "btn btn-secondary btn-sm poly-clean", hidden: true });
  s.simplifySlider = el("input", { type: "range", class: "poly-simplify-slider", min: "0", max: String(TOLERANCE_MAX), step: String(TOLERANCE_STEP), value: String(TOLERANCE_DEFAULT) });
  s.simplifyValue = el("span", { class: "poly-simplify-value" });
  s.simplifyLabel = el("label", { class: "poly-field poly-simplify", hidden: true }, el("span", { class: "poly-field-name" }), s.simplifySlider, s.simplifyValue);
  s.polygonOptions = el("div", { class: "poly-group" }, s.modes, s.snapLabel, s.simplifyLabel, s.convertButton, s.mergeButton, s.splitButton, s.cleanButton);
}

/**
 * Build the mask layer, the brush, click-to-segment and the strip of options that holds their buttons.
 * @param {Object} s - the state of the editor.
 */
export function buildTools(s) {
  s.layer = createMaskLayer({ host: s.surface });
  s.canvasElement = s.host.closest(".canvas");
  s.brush = createMaskBrush({
    surface: s.surface,
    layer: s.layer,
    shapes: () => s.shapes,
    visible: () => visible(s),
    selected: () => s.shapes.find((shape) => shape.id === s.selectedId) ?? null,
    currentClass: s.currentClass,
    classOf: s.classOf,
    digitOf: s.digitOf,
    pixels: (shape) => s.layer.stored(shape, s.maskUrl(shape.id)),
    image: () => s.size,
    scale: () => scale(s),
    toImage: (event) => toImage(s, event),
    newId: () => nextBoxId(s.taken),
    commit: (next, kind, id) => commitSelecting(s, next, kind, id),
    alpha: () => Math.min(1, s.fillShare + SELECT_BOOST),
    drawMasks: () => drawMasks(s),
    paintHud: () => paintHud(s),
    say: (key) => say(s, key),
    offerConvert: () => offerConvert(s),
    hasGuesses: () => s.hasGuesses(),
    coarse: () => coarse(s),
  });
  s.sam = createMaskSam({
    surface: s.surface,
    frame: s.canvasElement,
    layer: s.layer,
    service: s.segment,
    shapes: () => s.shapes,
    visible: () => visible(s),
    currentClass: s.currentClass,
    classOf: s.classOf,
    pixels: (shape) => s.layer.stored(shape, s.maskUrl(shape.id)),
    toImage: (event) => toImage(s, event),
    newId: () => nextBoxId(s.taken),
    imageSize: () => s.size,
    commit: (next, kind, id) => commitSelecting(s, next, kind, id),
    paintHud: () => paintHud(s),
    say: (key, params) => say(s, key, params),
    hasRegion: () => s.hasRegion(),
    useRegion: () => s.useRegion(),
    nextReady: (on) => s.onNextReady(on),
    coarse: () => coarse(s),
    picture: () => s.canvasElement?.querySelector(".canvas-img") ?? null,
  });
  s.options = el("div", { class: "poly-options", role: "group" }, s.polygonOptions, s.brush.options, s.sam.options);  // always shown: no jump of the image on a change of tool
}

/**
 * Wire the buttons of the polygon options.
 * @param {Object} s - the state of the editor.
 */
export function wireOptions(s) {
  s.addButton.addEventListener("click", () => setMode(s, "add"));
  s.cutButton.addEventListener("click", () => setMode(s, "cut"));
  s.snapBox.addEventListener("change", () => { s.snapEdges = s.snapBox.checked; });
  s.convertButton.addEventListener("click", () => convertToMask(s));
  s.mergeButton.addEventListener("click", () => mergeSelected(s));
  s.splitButton.addEventListener("click", () => splitSelected(s));
  s.cleanButton.addEventListener("click", () => openCleanUp(s));
  s.simplifySlider.addEventListener("input", () => { s.simplifyValue.textContent = `${formatNumber(Number(s.simplifySlider.value))} px`; });
  s.simplifySlider.addEventListener("change", () => simplifySelected(s, Number(s.simplifySlider.value)));  // one undo step per release
}
