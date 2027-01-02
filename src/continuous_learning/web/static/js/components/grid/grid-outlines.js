/**
 * The boxes, polygons and masks drawn on the thumbnails of a type of objects, in the colours of their classes (a mask
 * filled from its traced pixels), and the suggestions of a model that wait for an answer (dashed: a guess, never a
 * label; a suggested mask or region fills its pixels and a dashed box frames them, as on the Label screen; the dash
 * says the level, as there: long for Likely, even for Uncertain, dotted for Don't know, and the corner mark of the
 * tile counts them, and its tooltip gives their model scores), and
 * the switch of the grid toolbar that shows or hides them (with the object count of the corner mark). The switch is
 * remembered per project and starts on. The outlines of the tiles drawn together are read in one request
 * (`GET .../outlines?ids=`) and kept by image and object count, so scrolling back draws them without a request.
 * @module components/grid/grid-outlines
 */

import { ApiError, api } from "../../shell/api.js";
import { el, svg } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { isObjectType } from "../../shell/types.js";
import { outlineScores, showOutlineScores } from "./grid-score.js";

/** The most images read in one request. */
const BATCH_MAX = 120;
/** The class of the grid when the outlines are hidden. */
const HIDDEN = "hide-outlines";

/**
 * Give the name of the saved switch of a project.
 * @param {string} projectId - the project.
 * @returns {string} the preference name.
 */
function outlinesKey(projectId) {
  return `outlines_${projectId}`;
}

/**
 * Create the outlines of a grid.
 * @param {Object} options - the options.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type shown (nothing is drawn for a type of classes).
 * @param {Array<{id: string, color: string}>} options.classes - the classes, for their colours.
 * @param {HTMLElement} options.grid - the element of the grid, which hides the outlines when the switch is off.
 * @returns {{decorate: Function, button: HTMLElement|null, refresh: Function, setClasses: Function,
 *   forget: Function}} what draws a tile, the switch (null for a type of classes), a function that writes the switch
 *   again in the new language, one that takes new classes and one that forgets the outlines read (a job that writes
 *   suggestions may keep the counts of an image the same).
 */
export function createOutlines({ projectId, type, classes, grid }) {
  const o = { projectId, type, grid, cache: new Map(), waiting: new Map(), timer: 0 };
  setClasses(o, classes);
  o.shown = readSetting(outlinesKey(projectId), "1") !== "0";
  o.button = isObjectType(type) ? el("button", { type: "button", class: "btn btn-secondary btn-sm outlines-toggle", "data-outlines-toggle": "", onclick: () => toggle(o) }) : null;
  paintSwitch(o);
  return {
    decorate: (cell, image) => attach(o, cell, image),
    button: o.button,
    refresh: () => paintSwitch(o),
    setClasses: (next) => setClasses(o, next),
    forget: () => o.cache.clear(),
  };
}

/**
 * Take the classes again (after an import created some), for their colours.
 * @param {Object} o - the state of the outlines.
 * @param {Array<{id: string, color: string}>} next - the classes.
 */
function setClasses(o, next) {
  o.classes = new Map(next.map((item) => [item.id, item]));
}

/**
 * Write the switch and hide or show the outlines of the grid.
 * @param {Object} o - the state of the outlines.
 */
function paintSwitch(o) {
  o.grid.classList.toggle(HIDDEN, !o.shown);
  if (o.button) {
    o.button.setAttribute("aria-pressed", String(o.shown));
    o.button.title = t("ui.data.outlines.help");
    o.button.replaceChildren(icon(o.shown ? "eye" : "eye_off"), el("span", { text: t("ui.data.show_labels") }));
  }
}

/**
 * Turn the outlines on or off and remember it for the project.
 * @param {Object} o - the state of the outlines.
 */
function toggle(o) {
  o.shown = !o.shown;
  writeSetting(outlinesKey(o.projectId), o.shown ? "1" : "0");
  paintSwitch(o);
}

/**
 * Give the key of the outlines of an image: they change when its objects change.
 * @param {Object} image - the image as the grid has it.
 * @returns {string} the key.
 */
function keyOf(image) {
  return `${image.id}:${image.boxes ?? 0}:${image.masks ?? 0}:${image.suggestion?.level ?? ""}`;
}

/**
 * Draw the outlines of a tile now when they are known, else ask for them with the other tiles drawn together.
 * @param {Object} o - the state of the outlines.
 * @param {HTMLElement} cell - the tile.
 * @param {Object} image - its image.
 */
function attach(o, cell, image) {
  if (!isObjectType(o.type) || (!image.boxes && !image.suggestion?.level)) {
    return;
  }
  const key = keyOf(image);
  if (o.cache.has(key)) {
    draw(o, cell, image, ...o.cache.get(key));
    return;
  }
  const tiles = o.waiting.get(key) ?? { image, cells: [] };
  tiles.cells.push(cell);
  o.waiting.set(key, tiles);
  if (!o.timer) {
    o.timer = window.setTimeout(() => flush(o), 0);
  }
}

/**
 * Read the outlines of the tiles that wait, a batch at a time, and draw them.
 * @param {Object} o - the state of the outlines.
 * @returns {Promise<void>} resolves when every batch is drawn.
 */
async function flush(o) {
  o.timer = 0;
  const batch = [...o.waiting.entries()].slice(0, BATCH_MAX);
  for (const [key] of batch) {
    o.waiting.delete(key);
  }
  if (o.waiting.size > 0) {
    o.timer = window.setTimeout(() => flush(o), 0);
  }
  const ids = batch.map(([, tiles]) => tiles.image.id).join(",");
  let data;
  try {
    data = await api(`/api/projects/${o.projectId}/types/${o.type}/outlines?ids=${encodeURIComponent(ids)}`, { quiet: true });
  } catch (failure) {
    if (failure instanceof ApiError) {
      return;  // the tiles keep their picture and mark
    }
    throw failure;
  }
  for (const [key, tiles] of batch) {
    const items = data.items[tiles.image.id] ?? [];
    const guesses = data.guesses?.[tiles.image.id] ?? items.filter((item) => item.suggested).length;
    o.cache.set(key, [items, guesses]);
    for (const cell of tiles.cells) {
      if (cell.isConnected && cell.dataset.id === tiles.image.id) {
        draw(o, cell, tiles.image, items, guesses);
      }
    }
  }
}

/**
 * Draw the outlines on a tile, over the picture, in the frame of the image (the picture is fitted whole).
 * @param {Object} o - the state of the outlines.
 * @param {HTMLElement} cell - the tile.
 * @param {Object} image - its image, with `width` and `height`.
 * @param {Array<Object>} items - its outlines.
 * @param {number} guesses - how many suggestions wait on the image (the outlines stop at a cap).
 */
function draw(o, cell, image, items, guesses) {
  cell.querySelector(".thumb-outlines")?.remove();
  cell.dataset.guesses = String(guesses || "");  // the chip reads it again
  const count = cell.querySelector(".thumb-marks-guesses");
  if (count) {
    count.textContent = cell.dataset.guesses;
  }
  cell.dataset.scores = outlineScores(items, image);
  showOutlineScores(cell);
  const { width, height } = image;
  if (items.length === 0 || !width || !height) {
    return;
  }
  const layer = svg("svg", { class: "thumb-outlines", viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "xMidYMid meet", "aria-hidden": "true", focusable: "false" });
  for (const item of items) {
    const color = o.classes.get(item.class_id)?.color ?? "currentColor";
    for (const shape of shapesOf(item, width, height)) {
      shape.setAttribute("stroke", color);  // presentation attributes: the page policy refuses inline styles
      shape.setAttribute("fill", color);
      layer.append(shape);
    }
  }
  cell.querySelector(".thumb-img")?.after(layer);
}

/**
 * Build the path of the traced pixels of a mask: every ring, filled even-odd so the holes stay open.
 * @param {number[][][]} rings - the rings, relative to the image.
 * @param {number} width - the width of the image.
 * @param {number} height - the height of the image.
 * @returns {string} the `d` of the path.
 */
function ringsPath(rings, width, height) {
  return rings.map((ring) => `M${ring.map(([x, y]) => `${x * width},${y * height}`).join("L")}Z`).join("");
}

/**
 * Build the SVG of one outline in pixels of the image.
 * @param {{kind: string, bbox?: number[], points?: number[][], rings?: number[][][], suggested?: boolean,
 *   level?: string}} item - the outline, relative to the image; a suggestion is dashed by its level.
 * @param {number} width - the width of the image.
 * @param {number} height - the height of the image.
 * @returns {SVGElement[]} a polygon; the filled pixels of a mask (with the dashed box that frames them for a
 *   suggestion); or a rectangle: a box, or the frame of a mask whose pixels are not known; a suggestion is marked
 *   apart; none for nothing to draw.
 */
function shapesOf(item, width, height) {
  const kind = item.suggested ? `outline is-suggested is-${item.level ?? "likely"}` : "outline";
  if (item.points) {
    const points = item.points.map(([x, y]) => `${x * width},${y * height}`).join(" ");
    return [svg("polygon", { class: kind, points })];
  }
  const drawn = item.rings ? [svg("path", { class: item.suggested ? `${kind} is-fill` : kind, d: ringsPath(item.rings, width, height), "fill-rule": "evenodd" })] : [];
  if (item.bbox && (!item.rings || item.suggested)) {
    const [x, y, w, h] = item.bbox;
    const frame = item.kind === "box" && !item.suggested ? kind : `${kind} is-frame`;  // a box of a person is tinted
    drawn.push(svg("rect", { class: frame, x: x * width, y: y * height, width: w * width, height: h * height }));
  }
  return drawn;
}
