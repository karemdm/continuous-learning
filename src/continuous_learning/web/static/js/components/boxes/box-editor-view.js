/**
 * Drawing of the boxes in the `labels` layer: the shapes with their chips and handles, the readout of a box being drawn and the mark of the first corner.
 * @module components/boxes/box-editor-view
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { drawOrder } from "../box-pick.js";
import { keepChipsInside } from "../chip-fit.js";
import { onColor } from "../class-chip.js";
import { DENSE_BOXES_FROM, handlesFor } from "./box-geometry.js";
import { CHIP_MIN_HEIGHT, CHIP_MIN_WIDTH, CHIP_ROOM, COARSE, RING_ROOM, place } from "./box-editor-state.js";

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
    source: t(`ui.label.source.${box.source ?? "human"}`),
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
  return t("ui.boxes.size", { width: formatNumber(Math.round(box.bbox[2] * s.size.width)), height: formatNumber(Math.round(box.bbox[3] * s.size.height)) });
}

/**
 * Build the chip of a box: shortcut digit, class name and source icon, in the class colour.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {Object} box - the box.
 * @param {{id: string, name: string, color: string}|undefined} item - its class.
 * @returns {HTMLElement} the chip.
 */
function chip(s, box, item) {
  const digit = item ? s.digitOf(item.id) : null;
  const color = item ? item.color : "#808080";
  return el(
    "span",
    { class: "box-chip", style: `--c: ${color}; --on-c: ${onColor(color)}`, title: item ? item.name : box.class_id },
    digit === null ? null : el("span", { class: "box-chip-digit", text: String(digit) }),
    el("span", { class: "box-chip-name", text: item ? item.name : box.class_id }),
    el("span", { class: "box-chip-source" }, icon(box.source === "human" ? "person" : box.source === "corrected" ? "edit" : "check")),
  );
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
  if (was.node) {
    place(was.node, was.origin);
  }
}

/**
 * Build the element of one box: its outline, its chip (unless the box is small and neither selected nor hovered) and,
 * when it is selected with the select tool, its handles.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {{id: string, class_id: string, bbox: number[], source: string}} box - the box.
 * @param {DOMRect} rect - the frame of the layer on screen.
 * @returns {HTMLElement} the box.
 */
function shapeNode(s, box, rect) {
  const item = s.classOf(box.class_id);
  const selected = box.id === s.selectedId;
  const hovered = box.id === s.hoverId;
  const node = el("div", {
    class: "box-shape",
    "data-box": box.id,
    role: "img",
    "aria-label": describe(s, box),
    style: `--c: ${item ? item.color : "#808080"}`,
  });
  node.classList.toggle("is-selected", selected);
  node.classList.toggle("is-hovered", hovered);
  const apart = s.isolatedClass !== null && box.class_id !== s.isolatedClass;
  node.classList.toggle("is-dimmed", (s.hoverId !== null && !hovered && !selected) || (apart && !selected && !hovered));
  place(node, box.bbox);
  const screenW = box.bbox[2] * rect.width;
  const screenH = box.bbox[3] * rect.height;
  const small = screenW < CHIP_MIN_WIDTH || screenH < CHIP_MIN_HEIGHT;
  if (!small || selected || hovered) {
    const label = chip(s, box, item);
    label.classList.toggle("is-inside", box.bbox[1] * rect.height < CHIP_ROOM + (selected ? RING_ROOM : 0));
    label.classList.toggle("is-short", !small && !selected && !hovered && screenW < 2 * CHIP_MIN_WIDTH);
    if (!small && !selected && !hovered) {
      label.style.maxWidth = `${Math.max(screenW, CHIP_MIN_WIDTH)}px`;
    }
    node.append(label);
  }
  if (selected && s.tool === "select") {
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
  hideCoveringChips(nodes);
  keepChipsInside(s.surface, ".box-chip");
}

/**
 * Hide the chip of every box that is neither selected nor hovered when the chip would cover another box. The
 * boxes keep their size (small boxes are real objects); only the tag steps aside.
 * @param {HTMLElement[]} nodes - the box elements just drawn.
 */
function hideCoveringChips(nodes) {
  const rects = nodes.map((node) => node.getBoundingClientRect());
  nodes.forEach((node, index) => {
    const label = node.querySelector(":scope > .box-chip");
    if (!label || node.classList.contains("is-selected") || node.classList.contains("is-hovered")) {
      return;
    }
    const c = label.getBoundingClientRect();
    const covers = rects.some((r, other) => other !== index && c.left < r.right && c.right > r.left && c.top < r.bottom && c.bottom > r.top);
    label.classList.toggle("is-covering", covers);
  });
}
