/**
 * Drawing of the suggestions of a review: the fills, the outlines and the nodes.
 * @module components/shapes/review-draw
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { drawOrder } from "../box-pick.js";
import { keepChipsInside } from "../chip-fit.js";
import { levelText, suggestionChip } from "../provenance-chip.js";
import { DENSE_FROM } from "../label/label-config.js";
import { channels } from "./mask-layer.js";
import { FILL_ALPHA, FILL_ALPHA_SELECTED, FILL_PX, KIND_WORDS } from "./review-config.js";
import { classIdOf, visible, waiting } from "./review-derived.js";

/**
 * Say what a suggested mask or region is, for a screen reader and the tooltip.
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the suggestion.
 * @returns {string} for example "Suggestion, Snow, Uncertain, region 2 of 4. Not a label yet."
 */
export function describe(s, item) {
  const named = s.classOf(classIdOf(s, item));
  return t("ui.maskreview.describe", {
    name: named ? named.name : classIdOf(s, item),
    level: levelText(item.level),
    kind: t(KIND_WORDS[item.kind]),
    index: formatNumber(Math.max(1, waiting(s).indexOf(item) + 1)),
    total: formatNumber(waiting(s).length),
  });
}

/**
 * Address of the PNG of a suggestion.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @param {Object} item - the suggestion.
 * @returns {string} the route.
 */
function pixelsUrl(s, id, item) {
  return `${s.base}/suggestions/${encodeURIComponent(id)}/masks/${encodeURIComponent(item.id)}.png${s.revealed.has(id) ? "?include_reference=true" : ""}`;
}

/**
 * Read the PNG of a suggestion into a canvas that holds its colour where it is set (smaller than the image when the
 * image is large) and draw again when it is ready.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @param {Object} item - the suggestion.
 */
export async function loadFill(s, id, item) {
  const picture = new Image();
  picture.decoding = "async";
  picture.src = pixelsUrl(s, id, item);
  try {
    await picture.decode();
  } catch {
    return;
  }
  if (s.imageId() !== id || !s.items.includes(item)) {
    return;
  }
  const scale = Math.min(1, FILL_PX / Math.max(picture.naturalWidth, picture.naturalHeight));
  const width = Math.max(1, Math.round(picture.naturalWidth * scale));
  const height = Math.max(1, Math.round(picture.naturalHeight * scale));
  const work = document.createElement("canvas");
  work.width = width;
  work.height = height;
  const context = work.getContext("2d", { willReadFrequently: true });
  context.drawImage(picture, 0, 0, width, height);
  item.set = new Uint8Array(width * height);
  item.setSize = { width, height };
  const data = context.getImageData(0, 0, width, height);
  for (let index = 0; index < item.set.length; index += 1) {
    item.set[index] = data.data[index * 4] > 127 ? 1 : 0;
  }
  item.picture = data;
  render(s);
}

/**
 * Paint the fill of a suggestion in the colour of its class.
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the suggestion, with its pixels read.
 * @returns {HTMLCanvasElement|null} the canvas, or null while the pixels are not read.
 */
export function fillOf(s, item) {
  if (!item.picture) {
    return null;
  }
  const color = s.classOf(classIdOf(s, item))?.color ?? null;
  const key = `${color}|${item.id === s.selectedId}`;
  if (item.fillKey !== key) {
    const [red, green, blue] = channels(color ?? "#7f7f7f");
    const canvas = item.fill ?? el("canvas", { class: "sg-fill", "aria-hidden": "true" });
    canvas.width = item.setSize.width;
    canvas.height = item.setSize.height;
    const context = canvas.getContext("2d");
    const out = context.createImageData(canvas.width, canvas.height);
    for (let index = 0; index < item.set.length; index += 1) {
      if (item.set[index]) {
        out.data.set([red, green, blue, 255], index * 4);
      }
    }
    context.putImageData(out, 0, 0);
    canvas.style.opacity = String(item.id === s.selectedId ? FILL_ALPHA_SELECTED : FILL_ALPHA);
    item.fill = canvas;
    item.fillKey = key;
  }
  return item.fill;
}

/**
 * Place an element over a relative box.
 * @param {Object} s - the state of the editor.
 * @param {HTMLElement} node - the element.
 * @param {number[]} bbox - `[x, y, w, h]`.
 */
function place(s, node, [x, y, w, h]) {
  node.style.left = `${x * 100}%`;
  node.style.top = `${y * 100}%`;
  node.style.width = `${w * 100}%`;
  node.style.height = `${h * 100}%`;
}

/**
 * Build the dashed outline of a box: a white line, a black line and the dashed line of the level between them.
 * @param {Object} s - the state of the editor.
 * @returns {SVGElement} the outline.
 */
function outline(s) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "sg-line");
  svg.setAttribute("aria-hidden", "true");
  for (const part of ["white", "black", "dash"]) {
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("class", `sg-${part}`);
    rect.setAttribute("width", "100%");
    rect.setAttribute("height", "100%");
    svg.append(rect);
  }
  return svg;
}

/**
 * Build the outline element of one suggestion (the fill is drawn apart, under every outline).
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the suggestion.
 * @returns {HTMLElement} the outline with its tag.
 */
function node(s, item) {
  const named = s.classOf(classIdOf(s, item));
  const box = el(
    "div",
    {
      class: `sg-box sg-mask is-${item.level}${item.id === s.selectedId ? " is-selected" : ""}${item.pending ? " is-pending" : ""}${s.edits.has(item.id) ? " is-edited" : ""}${item.id === s.hoverId ? " is-hovered" : ""}${s.isolatedClass !== null && classIdOf(s, item) !== s.isolatedClass ? " is-apart" : ""}`,
      "data-sg": item.id,
      role: "img",
      "aria-label": describe(s, item),
      title: describe(s, item),
    },
    outline(s),
    el("span", { class: "sg-tag" }, suggestionChip(named ?? null, item.level)),
    el("span", { class: "sg-tick", style: `--c: ${named?.color ?? "var(--suggest-on-canvas)"}`, "aria-hidden": "true" }),
  );
  place(s, box, item.bbox);
  return box;
}

/**
 * Draw every suggestion again and tell the screen.
 * @param {Object} s - the state of the editor.
 */
export function render(s) {
  const drawn = drawOrder(s.items.filter((item) => visible(s, item)).map((item) => ({ id: item.id, bbox: item.bbox, item })));
  s.surface.classList.toggle("is-dense", drawn.length >= DENSE_FROM);
  const fills = drawn.map((entry) => fillOf(s, entry.item)).filter(Boolean);
  const paintable = s.editing && s.items.some((item) => item.id === s.selectedId && !item.pending && item.set);
  s.surface.replaceChildren(...fills, ...drawn.map((entry) => node(s, entry.item)), ...(paintable ? [s.fix.element] : []));
  keepChipsInside(s.surface, ".sg-tag");
  s.onChange();
}

/**
 * Mark the hovered suggestion on the image without drawing the rest again.
 * @param {Object} s - the state of the editor.
 */
export function paintHover(s) {
  for (const box of s.surface.querySelectorAll("[data-sg]")) {
    box.classList.toggle("is-hovered", box.dataset.sg === s.hoverId);
  }
}
