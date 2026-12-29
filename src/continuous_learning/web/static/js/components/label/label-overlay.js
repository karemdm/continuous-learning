/**
 * What the image viewer of Data draws over the picture, read-only: the label the image has, in its class colours.
 * A type of classes (classification, anomaly) shows the class as a chip in the top left corner of the picture; a
 * type of boxes draws its boxes with the class names; a segmentation type draws its polygons and masks. A
 * **Show labels** check turns the drawing on and off (on at first, remembered in the browser). The suggestions of a
 * model nobody answered yet are drawn too, as on the thumbnails of the grid and the Label screen: dashed, never a
 * solid line (a box keeps its class plate, with a dashed border; a suggested mask or region fills its pixels and a
 * dashed box frames them). An image kept to measure never shows a label it holds for the measure. Nothing here
 * changes a label: editing stays in Label.
 * @module components/label/label-overlay
 */

import { api } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { BOX_TYPES, SHAPE_TYPES, typePath } from "../../shell/types.js";
import { classChip, classSwatch } from "../class-chip.js";
import { isNoneOfThese, labelClasses, noneChip } from "../class-set.js";
import { drawBox, drawPolygon, overlaySize, tintedMask } from "../shapes/shape-overlay.js";

/** The browser setting that keeps the **Show labels** check (`on` or `off`). */
const SETTING = "viewer_labels";
/** What an unknown class looks like (a class removed since the label was written). */
const UNKNOWN = { name: "?", color: "#808080" };
/** The kinds of objects and suggestions whose pixels are a PNG. */
const PIXEL_KINDS = new Set(["mask", "region"]);

/**
 * Tell how a type shows its label over the picture.
 * @param {string} type - the annotation type id.
 * @returns {"shapes"|"boxes"|"class"} polygons and masks, boxes, or one class for the whole image.
 */
export function overlayKind(type) {
  if (SHAPE_TYPES.has(type)) {
    return "shapes";
  }
  return BOX_TYPES.has(type) ? "boxes" : "class";
}

/**
 * Tell whether an image is kept to measure and nobody has seen its reference, so nothing of its label is shown.
 * @param {{reference?: {seen?: boolean}}} image - the image as the grid has it.
 * @returns {boolean} true when the viewer draws nothing over it.
 */
export function heldBack(image) {
  return Boolean(image.reference) && !image.reference.seen;
}

/**
 * Build the plate with the class name of a box, placed on its top left corner (inside the box when the box touches
 * the top of the image), because colour alone is not a code for a class.
 * @param {{bbox: number[]}} box - the box, relative to the image.
 * @param {{name: string, color: string}} item - its class.
 * @param {string|boolean} [suggested] - the level of a box a model suggested, or true (the plate has a dashed
 *   border, dotted for Don't know); false for a label.
 * @returns {HTMLElement} the plate.
 */
export function boxPlate(box, item, suggested = false) {
  const [x, y] = box.bbox;
  const inside = y < 0.05 ? " is-inside" : "";
  const guess = suggested ? ` is-suggested${typeof suggested === "string" ? ` is-${suggested}` : ""}` : "";
  const at = `inset-inline-start: ${x * 100}%; inset-block-start: ${y * 100}%`;
  return el("span", { class: `lightbox-plate${inside}${guess}`, style: at }, classSwatch(item), el("span", { class: "lightbox-plate-name", text: item.name }));
}

/**
 * Give what the viewer draws of a label, in paint order: its objects, then the suggestions nobody answered yet that
 * have a place on the picture (a box, a polygon, or the pixels of a mask), as the thumbnails of the grid do.
 * @param {{objects?: Array<Object>, suggestions?: Array<Object>}} label - the label of the image.
 * @returns {Array<{shape: Object, suggested: string|boolean}>} the shapes, a suggestion marked `suggested` by its
 *   level (true when it has none), which sets its dashes.
 */
export function drawnShapes(label) {
  const objects = (label.objects ?? []).map((shape) => ({ shape, suggested: false }));
  const guesses = (label.suggestions ?? []).filter((shape) => shape.points || shape.bbox).map((shape) => ({ shape, suggested: shape.level ?? true }));
  return [...objects, ...guesses];
}

/**
 * Draw the objects of a label (boxes, or polygons and masks) on the canvas.
 * @param {Object} s - the state of the overlay.
 * @param {Object} image - the image on screen.
 * @param {number} mine - the turn of this drawing; a newer image stops it.
 * @returns {Promise<void>} resolves when drawn, or when a newer image replaced this one.
 */
async function drawObjects(s, image, mine) {
  const size = overlaySize(image.width, image.height);
  s.canvas.width = size.width;
  s.canvas.height = size.height;
  s.plates.replaceChildren();
  if (heldBack(image)) {
    return;
  }
  const path = `${s.base}/labels/${encodeURIComponent(image.id)}`;
  let label;
  try {
    label = await api(path, { quiet: true });
  } catch (error) {
    return;
  }
  const guesses = `${s.base}/suggestions/${encodeURIComponent(image.id)}`;
  const layers = await Promise.all(drawnShapes(label).map(async ({ shape, suggested }) => {
    const item = s.classOf(shape.class ?? shape.class_id) ?? UNKNOWN;
    const url = `${suggested ? guesses : path}/masks/${encodeURIComponent(shape.id)}.png`;
    return { shape, item, suggested, mask: PIXEL_KINDS.has(shape.kind) ? await tintedMask(url, item.color, size) : undefined };
  }));
  if (mine !== s.token) {
    return;
  }
  const context = s.canvas.getContext("2d");
  for (const layer of layers) {
    if (layer.mask) {  // null when its PNG could not be read
      context.drawImage(layer.mask, 0, 0);
    }
    if (layer.mask !== undefined && !layer.suggested) {
      continue;  // a mask of a person is its pixels; the box of a suggested one frames them
    }
    if (layer.shape.points) {
      drawPolygon(context, layer.shape, layer.item.color, size, layer.suggested);
    } else if (layer.shape.bbox && (s.kind === "boxes" || layer.suggested)) {
      drawBox(context, layer.shape, layer.item.color, size, layer.suggested);
      if (s.kind === "boxes") {
        s.plates.append(boxPlate(layer.shape, layer.item, layer.suggested));
      }
    }
  }
}

/**
 * Show the classes of an image of a type of classes as chips (none when the image has no label of a person): every
 * class in a project with several classes per image, or "none of these".
 * @param {Object} s - the state of the overlay.
 * @param {{label?: {class_id: string, classes?: string[]}}} image - the image as the grid has it.
 */
function showClass(s, image) {
  const shown = !heldBack(image);
  const items = shown ? labelClasses(image).map((id) => s.classOf(id)).filter(Boolean) : [];
  const none = shown && isNoneOfThese(image);
  s.chip.replaceChildren(...items.map((item) => classChip(item)), ...(none ? [noneChip()] : []));
  s.chip.hidden = items.length === 0 && !none;
}

/**
 * Turn the drawing on or off, and remember it.
 * @param {Object} s - the state of the overlay.
 * @param {boolean} on - true to show the labels.
 */
function setShown(s, on) {
  s.element.hidden = !on;
  writeSetting(SETTING, on ? "on" : "off");
}

/**
 * Create the overlay of the labels of one type of a project.
 * @param {Object} options - what it draws.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type.
 * @param {Function} options.classOf - gives the class (`{name, color}`) of a class id; null when unknown.
 * @returns {{element: HTMLElement, control: HTMLElement, show: Function}} the layer to place over the picture
 *   (`element`), the **Show labels** check (`control`) and `show(image)`, which draws the label of an image.
 */
export function createLabelOverlay({ projectId, type, classOf }) {
  const canvas = el("canvas", { class: "lightbox-shapes" });
  const chip = el("div", { class: "lightbox-class", hidden: true });
  const on = readSetting(SETTING, "on") !== "off";
  const plates = el("div", { class: "lightbox-plates" });
  const s = { kind: overlayKind(type), base: typePath(projectId, type), classOf, canvas, chip, plates, token: 0 };
  s.element = el("div", { class: "lightbox-marks", "aria-hidden": "true", hidden: !on }, canvas, plates, chip);
  const box = el("input", { type: "checkbox", class: "lightbox-toggle-box" });
  box.checked = on;
  box.addEventListener("change", () => setShown(s, box.checked));
  const control = el("label", { class: "lightbox-toggle" }, box, el("span", { text: t("ui.data.show_labels") }));
  return {
    element: s.element,
    control,
    /**
     * Draw the label of an image.
     * @param {Object} image - the image on screen, as the grid has it.
     * @returns {Promise<void>} resolves when it is drawn.
     */
    async show(image) {
      s.token += 1;
      if (s.kind === "class") {
        showClass(s, image);
        return;
      }
      await drawObjects(s, image, s.token);
    },
  };
}
