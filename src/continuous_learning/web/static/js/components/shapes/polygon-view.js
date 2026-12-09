/**
 * Drawing of the polygon editor: the shapes, the masks, the chips, the handles, the polygon being drawn and the HUD.
 * @module components/shapes/polygon-view
 */

import { el, svg } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { keepChipsInside } from "../chip-fit.js";
import { onColor } from "../class-chip.js";
import {
  CHIP_MIN_HEIGHT,
  CHIP_MIN_WIDTH,
  CHIP_ROOM,
  DIM,
  EDGE_ALPHA,
  EDGE_DIM,
  HOVER_BOOST,
  RING_ROOM,
  SELECT_BOOST,
} from "./polygon-config.js";
import { TOLERANCE_DEFAULT } from "./polygon-convert.js";
import { tracedPolygon } from "./polygon-edit.js";
import { MIN_POINTS, ringPath, ringsOf, screenDistance } from "./polygon-geometry.js";
import { shapeDrawOrder, vertexKey } from "./polygon-helpers.js";
import { placeAt, reach, scale, selectedPolygon, visible } from "./polygon-query.js";

/**
 * Build the chip of a shape: shortcut digit, class name and source icon, in the class colour.
 * @param {Object} s - the state of the editor.
 * @param {Object} shape - the shape.
 * @param {{id: string, name: string, color: string}|undefined} item - its class.
 * @returns {HTMLElement} the chip.
 */
function chip(s, shape, item) {
  const digit = item ? s.digitOf(item.id) : null;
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
 * @param {Object} s - the state of the editor.
 * @param {SVGElement} group - the group of the shape.
 * @param {string} d - the path data.
 * @param {boolean} ring - draw the selected ring too.
 */
function outline(s, group, d, ring) {
  if (ring) {
    group.append(svg("path", { class: "poly-ring-white", d }), svg("path", { class: "poly-ring-selected", d }), svg("path", { class: "poly-ring-black", d }));
  }
  group.append(svg("path", { class: "poly-fill", d, "fill-rule": "evenodd" }), svg("path", { class: "poly-white", d }), svg("path", { class: "poly-black", d }), svg("path", { class: "poly-line", d }));
}

/**
 * Draw one shape.
 * @param {Object} s - the state of the editor.
 * @param {Object} shape - the polygon or mask.
 * @returns {SVGElement} its group.
 */
function drawShape(s, shape) {
  const item = s.classOf(shape.class_id);
  const selected = shape.id === s.selectedId;
  const hovered = shape.id === s.hoverId;
  const group = svg("g", { class: "poly-shape", "data-shape": shape.id, style: `--c: ${item ? item.color : "#808080"}` });
  group.classList.toggle("is-selected", selected);
  group.classList.toggle("is-hovered", hovered);
  const apart = s.isolatedClass !== null && shape.class_id !== s.isolatedClass;
  group.classList.toggle("is-dimmed", (s.hoverId !== null && !hovered && !selected) || (apart && !selected && !hovered));
  if (shape.kind === "polygon") {
    outline(s, group, ringsOf(shape).map((ring) => ringPath(ring, s.size)).join(""), selected);
    if (selected) {
      for (const hole of shape.holes ?? []) {
        group.append(svg("path", { class: "poly-hole", d: ringPath(hole, s.size), style: `fill: url(#poly-hatch-${s.uid})` }));
      }
    }
    return group;
  }
  if (selected || hovered) {  // the pixels are on the mask layer; the SVG has the lines around the box
    const [x, y, w, h] = shape.bbox;
    const box = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
    const d = ringPath(box, s.size);
    group.append(svg("path", { class: "poly-white", d }), svg("path", { class: "poly-black", d }), svg("path", { class: "poly-line", d }));
    if (selected) {
      group.prepend(svg("path", { class: "poly-ring-white", d }), svg("path", { class: "poly-ring-selected", d }), svg("path", { class: "poly-ring-black", d }));
    }
  }
  return group;
}

/**
 * Draw the shapes, keeping lines a constant number of screen pixels.
 * @param {Object} s - the state of the editor.
 */
export function drawShapes(s) {
  const shown = scale(s);
  const unit = s.size.width / shown.width;
  s.drawing.setAttribute("viewBox", `0 0 ${s.size.width} ${s.size.height}`);
  s.drawing.style.setProperty("--u", String(unit));
  s.hatch.setAttribute("width", String(6 * unit));
  s.hatch.setAttribute("height", String(6 * unit));
  for (const rect of [s.hatchWhite, s.hatchBlack]) {
    rect.setAttribute("width", String(1.5 * unit));
    rect.setAttribute("height", String(6 * unit));
  }
  s.hatchBlack.setAttribute("x", String(1.5 * unit));
  s.shapesGroup.replaceChildren(...shapeDrawOrder(visible(s)).map((shape) => drawShape(s, shape)));
  drawMasks(s);
}

/**
 * Draw the masks on their layer: the class colour at the fill of the layer, more when hovered or selected, less
 * when dimmed; the mask a stroke is painting is on the stroke canvas instead.
 * @param {Object} s - the state of the editor.
 */
export function drawMasks(s) {
  const hide = s.brush.hidden();
  const items = [];
  for (const shape of shapeDrawOrder(visible(s))) {
    if (shape.kind !== "mask" || shape.id === hide) {
      continue;
    }
    const bits = s.layer.stored(shape, s.maskUrl(shape.id));
    if (!bits) {
      continue;
    }
    const selected = shape.id === s.selectedId;
    const hovered = shape.id === s.hoverId;
    const apart = s.isolatedClass !== null && shape.class_id !== s.isolatedClass;
    const dimmed = (s.hoverId !== null && !hovered && !selected) || (apart && !selected && !hovered);
    const alpha = (s.fillShare + (selected ? SELECT_BOOST : hovered ? HOVER_BOOST : 0)) * (dimmed ? DIM : 1);
    const edge = dimmed ? EDGE_DIM : selected || hovered ? 1 : EDGE_ALPHA;
    items.push({ bits, color: s.classOf(shape.class_id)?.color ?? "#808080", alpha, edge });
  }
  s.layer.render(items);
}

/**
 * Draw the handles: the vertices of the selected polygon (when nothing is being drawn), the handle of the edge under
 * the pointer, and the vertices of the polygon being drawn.
 * @param {Object} s - the state of the editor.
 */
export function drawHandles(s) {
  const nodes = [];
  const polygon = selectedPolygon(s);
  if (s.draft === null && polygon !== null && s.tool !== "pan") {
    const rings = ringsOf(polygon);
    const total = rings.reduce((sum, ring) => sum + ring.length, 0);
    let number = 0;
    rings.forEach((ring, ringIndex) => {
      ring.forEach((point, index) => {
        number += 1;
        const node = el("span", { class: "poly-vertex", "data-ring": ringIndex, "data-index": index, title: t("ui.shapes.point", { index: number, total }) });
        node.classList.toggle("is-picked", s.picked.has(vertexKey(ringIndex, index)));
        placeAt(s, node, point);
        nodes.push(node);
      });
    });
    if (s.edgeHover !== null) {
      const node = el("span", { class: "poly-edge", "data-ring": s.edgeHover.ring, "data-edge": s.edgeHover.index, title: t("ui.shapes.edge") });
      placeAt(s, node, s.edgeHover.point);
      nodes.push(node);
    }
  }
  if (s.draft !== null) {
    s.draft.points.forEach((point, index) => {
      const node = el("span", { class: index === 0 ? "poly-vertex is-draft is-first" : "poly-vertex is-draft", "data-draft": index });
      if (index === 0 && s.draft.points.length >= MIN_POINTS) {
        node.title = t("ui.shapes.close_here");
        node.classList.toggle("is-ready", s.draft.cursor !== null && screenDistance(s.draft.cursor, point, scale(s)) <= reach(s));
      }
      placeAt(s, node, point);
      nodes.push(node);
    });
  }
  s.handles.replaceChildren(...nodes);
}

/**
 * Draw the polygon being drawn: its edges, the rubber band to the pointer and the ghost edge back to the first vertex.
 * @param {Object} s - the state of the editor.
 */
export function drawDraft(s) {
  s.draftGroup.replaceChildren();
  if (s.draft === null) {
    return;
  }
  const color = s.currentClass()?.color ?? "#808080";
  s.draftGroup.style.setProperty("--c", color);
  const d = ringPath(s.draft.points, s.size, false);
  s.draftGroup.append(svg("path", { class: "poly-white", d }), svg("path", { class: "poly-draft-line", d }));
  if (s.draft.cursor !== null && s.draft.points.length > 0) {
    const last = s.draft.points[s.draft.points.length - 1];
    const band = ringPath([last, s.draft.cursor], s.size, false);
    s.draftGroup.append(svg("path", { class: "poly-white", d: band }), svg("path", { class: "poly-band", d: band }));
    if (s.draft.points.length >= 2) {
      s.draftGroup.append(svg("path", { class: "poly-ghost", d: ringPath([s.draft.cursor, s.draft.points[0]], s.size, false) }));
    }
  }
}

/**
 * Write the HUD: what the keys do with the tool now, the number of vertices, and the buttons that close the
 * polygon and remove its last vertex (the ways without a keyboard or a double click).
 * @param {Object} s - the state of the editor.
 */
export function paintHud(s) {
  const show = s.tool === "polygon" || s.brush.active() || s.sam.active() || (s.tool === "select" && s.selectedId !== null);
  s.hud.hidden = !show;
  if (!show) {
    return;
  }
  if (s.sam.active()) {
    const now = s.sam.hud();
    s.hudText.textContent = s.message !== null ? t(s.message.key, s.message.params) : t(now.key, now.params);
    s.hud.classList.toggle("is-message", s.message !== null);
    s.hudCount.hidden = now.count === "";
    s.hudCount.textContent = now.count;
    s.removeButton.hidden = true;
    s.closeButton.hidden = true;
    s.doneButton.hidden = true;
    return;
  }
  s.doneButton.hidden = !s.brush.active() || s.selectedId === null;
  if (s.brush.active()) {
    const now = s.brush.hud(s.canvasElement?.matches(":focus-visible") ?? false);  // the keyboard pen: only when the keys brought the focus
    s.hudText.textContent = s.message !== null ? t(s.message.key, s.message.params) : t(now.key, now.params);
    s.hud.classList.toggle("is-message", s.message !== null);
    s.hudCount.hidden = false;
    s.hudCount.textContent = now.count;
    s.removeButton.hidden = true;
    s.closeButton.hidden = true;
    return;
  }
  let key;
  if (s.message !== null) {
    key = s.message.key;
  } else if (s.draft !== null) {
    key = "ui.shapes.hud.drawing";
  } else if (s.tool === "polygon") {
    key = s.mode === "cut" ? "ui.shapes.hud.cut" : "ui.shapes.hud.start";
  } else {
    key = selectedPolygon(s) ? "ui.shapes.hud.edit" : "ui.shapes.hud.select";
  }
  s.hudText.textContent = t(key, { name: s.currentClass()?.name ?? "", ...(s.message?.params ?? {}) });
  s.hud.classList.toggle("is-message", s.message !== null);
  const counting = s.draft !== null;
  s.hudCount.hidden = !counting && s.snapped === null;
  s.hudCount.textContent = s.snapped !== null ? t("ui.shapes.snapped") : counting ? t("ui.shapes.points", { count: s.draft.points.length }) : "";
  s.removeButton.hidden = !counting;
  s.closeButton.hidden = !counting;
  s.closeButton.disabled = counting && s.draft.points.length < MIN_POINTS;
}

/**
 * Show where the pointer snaps (or hide the mark).
 * @param {Object} s - the state of the editor.
 * @param {{point: number[], kind: string}|null} found - the snap, or null.
 */
export function showSnap(s, found) {
  s.snapped = found;
  s.snapMark.hidden = found === null;
  if (found !== null) {
    placeAt(s, s.snapMark, found.point);
  }
}

/**
 * Draw everything again (after a change of the list, the selection, the hover, the tool or the zoom).
 * @param {Object} s - the state of the editor.
 */
export function render(s) {
  drawShapes(s);
  drawChips(s);
  drawHandles(s);
  drawDraft(s);
  paintHud(s);
  paintShapeOptions(s);
}

/**
 * Show the options of the selected polygon: Convert to mask, and Simplify when it came from a mask.
 * @param {Object} s - the state of the editor.
 */
function paintShapeOptions(s) {
  s.convertButton.hidden = selectedPolygon(s) === null;
  const traced = tracedPolygon(s);
  s.simplifyLabel.hidden = traced === null;
  s.simplifySlider.value = String(traced?.tolerance ?? TOLERANCE_DEFAULT);
  s.simplifyValue.textContent = `${formatNumber(Number(s.simplifySlider.value))} px`;
}

/**
 * Draw the chips of the shapes, above their boxes (the selected or hovered one always shows it).
 * @param {Object} s - the state of the editor.
 */
export function drawChips(s) {
  const shown = scale(s);
  const anchors = shapeDrawOrder(visible(s)).map((shape) => chipAnchor(s, shape, shown));
  s.chips.replaceChildren(...anchors.filter(Boolean));
  keepChipsInside(s.surface, ".box-chip");
}

/**
 * Build the anchor of the chip of one shape: its box with the chip inside, or null when the box is too small and the
 * shape is neither selected nor hovered.
 * @param {Object} s - the state of the editor.
 * @param {Object} shape - the polygon or mask.
 * @param {{width: number, height: number}} shown - the size of the image on screen.
 * @returns {HTMLElement|null} the anchor, or null.
 */
function chipAnchor(s, shape, shown) {
  const item = s.classOf(shape.class_id);
  const selected = shape.id === s.selectedId;
  const hovered = shape.id === s.hoverId;
  const screenW = shape.bbox[2] * shown.width;
  const screenH = shape.bbox[3] * shown.height;
  const small = screenW < CHIP_MIN_WIDTH || screenH < CHIP_MIN_HEIGHT;
  if (small && !selected && !hovered) {
    return null;
  }
  const anchor = el("div", { class: "poly-anchor" });
  anchor.classList.toggle("is-selected", selected);
  const apart = s.isolatedClass !== null && shape.class_id !== s.isolatedClass;
  anchor.classList.toggle("is-dimmed", (s.hoverId !== null && !hovered && !selected) || (apart && !selected && !hovered));
  const [x, y, w, h] = shape.bbox;
  anchor.style.left = `${x * 100}%`;
  anchor.style.top = `${y * 100}%`;
  anchor.style.width = `${w * 100}%`;
  anchor.style.height = `${h * 100}%`;
  const label = chip(s, shape, item);
  label.classList.toggle("is-inside", y * shown.height < CHIP_ROOM + (selected ? RING_ROOM : 0));
  anchor.append(label);
  return anchor;
}
