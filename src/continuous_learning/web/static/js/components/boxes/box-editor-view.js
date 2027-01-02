/**
 * Drawing of the boxes in the `labels` layer: the shapes with their chips and handles, the readout of a box being drawn and the mark of the first corner.
 * @module components/boxes/box-editor-view
 */

import { el } from "../../shell/dom.js";
import { boxSizeText, formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { drawOrder } from "./box-pick.js";
import { fitChips, keepChipsInside, tickCrowdedChips } from "../chip-fit.js";
import { trackText } from "../object-tracks.js";
import { shapeChip } from "../shapes/shape-chip.js";
import { sourceOfShape } from "../shapes/shape-words.js";
import { DENSE_BOXES_FROM, handlesFor, place } from "./box-geometry.js";
import { CHIP_ROOM, COARSE } from "./box-editor-state.js";

/**
 * Say what a box is, for a screen reader, a tooltip and the Shapes list.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {{class_id: string, bbox: number[], source: string}} box - the box.
 * @returns {string} for example "Box, class Scratch, set by you, at 40, 12, 142 by 96 pixels".
 */
export function describe(s, box) {
  const item = s.classOf(box.class_id);
  return t("ui.boxes.describe", {
    name: item ? item.name : box.class_id,
    source: sourceOfShape(box.source),
    ...framePixels(s.size, box),
  });
}

/**
 * Give the top-left corner and the size of a box in pixels of the image, written for the language.
 * @param {{width: number, height: number}} size - the size of the image in pixels.
 * @param {{bbox: number[]}} box - the box, or the frame of a shape, in fractions of the image.
 * @returns {{x: string, y: string, width: string, height: string}} the four numbers.
 */
export function framePixels(size, box) {
  const [x, y, width, height] = box.bbox;
  return {
    x: formatNumber(Math.round(x * size.width)),
    y: formatNumber(Math.round(y * size.height)),
    width: formatNumber(Math.round(width * size.width)),
    height: formatNumber(Math.round(height * size.height)),
  };
}

/**
 * Give the size of a box with the place of its top-left corner, for the tooltip of its row in the Shapes list.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {{bbox: number[]}} box - the box.
 * @returns {string} for example "142 × 96 px, at 40, 12".
 */
export function detailText(s, box) {
  const { x, y } = framePixels(s.size, box);
  return t("ui.boxes.detail", { size: sizeText(s, box), x, y });
}

/**
 * Give the size of a box in pixels of the image.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {{bbox: number[]}} box - the box.
 * @returns {string} for example "142 × 96 px".
 */
export function sizeText(s, box) {
  return boxSizeText(box.bbox, s.size);
}

/**
 * Show the first corner of a box drawn with two taps (or hide the mark).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {{x: number, y: number}|null} at - the corner, relative, or null.
 */
export function showCorner(s, at) {
  s.marker.hidden = at === null;
  if (at !== null) {
    s.marker.style.left = `${at.x * 100}%`;
    s.marker.style.top = `${at.y * 100}%`;
  }
}

/**
 * Show the size of the box being drawn next to it, in image pixels.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number[]} bbox - the box.
 */
export function showReadout(s, bbox) {
  s.readout.hidden = false;
  s.readout.textContent = sizeText(s, { bbox });
  s.readout.style.left = `${(bbox[0] + bbox[2]) * 100}%`;
  s.readout.style.top = `${(bbox[1] + bbox[3]) * 100}%`;
}

/**
 * Stop the stroke a finger started, because a second finger landed: nothing is committed.
 * @param {Object} s - the state of the editor (`createEditorState`).
 */
export function dropStroke(s) {
  if (s.gesture === null) {
    return;
  }
  const was = s.gesture;
  s.gesture = null;
  s.draft.hidden = true;
  s.readout.hidden = true;
  for (const item of was.moving ?? [was]) {
    if (item.node) {
      place(item.node, item.origin);
    }
  }
}

/**
 * Tell whether a box is dimmed: another box is hovered, or the classes are isolated and this one is not in the class.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {{id: string, class_id: string}} box - the box.
 * @returns {boolean} true to dim it (a selected or hovered box never is).
 */
function isDimmed(s, box) {
  if (s.group.has(box.id) || box.id === s.hoverId) {
    return false;
  }
  return s.hoverId !== null || (s.isolatedClass !== null && box.class_id !== s.isolatedClass);
}

/**
 * Build the element of one box: its outline (dashed while the box is filled between keyframes of its track), its chip
 * (the class name and the track; its place in the list and its source too when the box is selected or hovered) and, when it is the only box selected with the select tool, its handles (with several
 * selected a handle would seem to resize them all, so none is drawn: a drag moves the group).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {{id: string, class_id: string, bbox: number[], source: string}} box - the box.
 * @param {DOMRect} rect - the frame of the layer on screen.
 * @returns {HTMLElement} the box.
 */
function shapeNode(s, box, rect) {
  const item = s.classOf(box.class_id);
  const selected = s.group.has(box.id);
  const hovered = box.id === s.hoverId;
  const node = el("div", {
    class: "box-shape",
    "data-box": box.id,
    role: "img",
    "aria-label": [describe(s, box), trackText(box, t)].filter(Boolean).join(", "),
    style: `--c: ${item ? item.color : "#808080"}`,
  });
  node.classList.toggle("is-interpolated", box.interpolated === true);  // filled between keyframes: dashed
  node.classList.toggle("is-selected", selected);
  node.classList.toggle("is-hovered", hovered);
  node.classList.toggle("is-dimmed", isDimmed(s, box));
  place(node, box.bbox);
  const screenW = box.bbox[2] * rect.width;
  const screenH = box.bbox[3] * rect.height;
  const label = shapeChip(item, box, box.track ? 0 : s.boxes.indexOf(box) + 1);  // a tracked box shows its ID only
  label.classList.toggle("is-inside", box.bbox[1] * rect.height < CHIP_ROOM);
  if (box.track) {
    label.querySelector(".box-chip-name").after(el("span", { class: "box-chip-track", text: trackText(box, t, true) }));
  }
  node.append(label);
  if (selected && s.group.size === 1 && s.tool === "select") {
    node.append(...handlesFor(screenW, screenH, window.matchMedia(COARSE).matches).map((handle) => el("span", { class: "box-handle", "data-handle": handle, "aria-hidden": "true" })));
  }
  return node;
}

/**
 * Draw every box again (after a change of the list, the selection, the hover or the zoom).
 * @param {Object} s - the state of the editor (`createEditorState`).
 */
export function render(s) {
  const rect = s.surface.getBoundingClientRect();
  const nodes = drawOrder(s.boxes.filter((box) => !s.hiddenIds.has(box.id))).map((box) => shapeNode(s, box, rect));
  s.shapes.replaceChildren(...nodes);
  s.surface.classList.toggle("is-dense", s.boxes.length >= DENSE_BOXES_FROM);
  moveCoveringChips(nodes);
  fitChips(s.surface, ".box-chip");
}

/**
 * Move inside its box the chip of every box that is neither selected nor hovered when, above the box, the chip would
 * cover another box. The boxes keep their size (small boxes are real objects); only the tag steps aside, never away.
 * Every rectangle is read before any class is written, so the page lays out once.
 * @param {HTMLElement[]} nodes - all the box elements of the layer.
 * @param {HTMLElement[]} [check] - the ones whose chip is checked (default: all of them).
 */
function moveCoveringChips(nodes, check = nodes) {
  const rects = nodes.map((node) => node.getBoundingClientRect());
  const covering = check.filter((node) => {
    const label = node.querySelector(":scope > .box-chip");
    if (!label || node.classList.contains("is-selected") || node.classList.contains("is-hovered")) {
      return false;
    }
    const c = label.getBoundingClientRect();
    const index = nodes.indexOf(node);
    return rects.some((r, other) => other !== index && c.left < r.right && c.right > r.left && c.top < r.bottom && c.bottom > r.top);
  });
  for (const node of covering) {
    node.querySelector(":scope > .box-chip").classList.add("is-inside");
  }
}

/**
 * Show a change of the hovered box without drawing every box again: only the box that was hovered and the one that is
 * now get a new element, and the other boxes are dimmed or undimmed (a class toggle) when the hover starts or ends.
 * @param {Object} s - the state of the editor (`createEditorState`); `hoverId` is already the new one.
 * @param {string|null} previous - the id of the box that was hovered.
 */
export function paintHover(s, previous) {
  const rect = s.surface.getBoundingClientRect();
  const byId = new Map(s.boxes.map((box) => [box.id, box]));
  const nodes = [...s.shapes.children];
  const redrawn = [];
  for (const [at, node] of nodes.entries()) {
    const box = byId.get(node.dataset.box);
    if (node.dataset.box === previous || node.dataset.box === s.hoverId) {
      nodes[at] = shapeNode(s, box, rect);
      node.replaceWith(nodes[at]);
      redrawn.push(nodes[at]);
    } else if ((previous === null) !== (s.hoverId === null)) {
      node.classList.toggle("is-dimmed", isDimmed(s, box));
    }
  }
  moveCoveringChips(nodes, redrawn);
  for (const node of redrawn) {
    keepChipsInside(s.surface, ".box-chip", node);
  }
  tickCrowdedChips([...s.shapes.querySelectorAll(".box-chip")]);
}
