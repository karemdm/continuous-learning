/**
 * Drawing the similarity map on its canvas: cluster outlines and numbers, the outlines of the saved regions, the points, the
 * selection, the draft being drawn and the handles of a region being edited. Colours come from the tokens of the
 * page, read when drawing, so the map follows the theme.
 * @module components/curation/map-render
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { PALETTE_SIZE } from "../class-chip.js";
import { clusterShapes, convexHull, toScreen } from "./map-geometry.js";
import { roleRank } from "./curation-text.js";

const DOT = 3.2;  // the dot of a large map; a small map draws larger dots (see dotRadius)
const RING_GAP = 1.8;  // the ring of a selected point, this far out of its dot
const PLATE_PAD = 4;  // px between the number of a cluster and the edge of its plate
const HANDLE = 5;
const HANDLE_HOVER = 7;  // the handle under the pointer grows
const HANDLE_RING = 4;  // and gets a ring this far out
const LABEL_LINE = 15;  // px between the names of two regions
const KEPT_RANK = 1_000_000;  // in the legend, the images kept to measure come after the classes, tasks or copies
const NONE_RANK = KEPT_RANK + 1;  // and those with no class, task or copy come last
const ROLE_KEYS = { taught: "ui.curation.role.taught", measure: "ui.curation.role.measure", in_progress: "ui.curation.role.in_progress" };

/**
 * Read one token of the page as a colour the canvas understands. A token written with `light-dark()` is resolved
 * through a hidden element, since the canvas does not take that function.
 * @param {CSSStyleDeclaration} style - the computed style of the page.
 * @param {string} name - the token, for example `--text`.
 * @returns {string} its colour (a grey when the page does not define it).
 */
function readToken(style, name) {
  const raw = style.getPropertyValue(name).trim();
  if (raw === "" || raw.startsWith("#")) {
    return raw || "#888888";
  }
  const probe = el("span", { hidden: true, style: `color: var(${name})` });
  document.body.append(probe);
  const resolved = getComputedStyle(probe).color;
  probe.remove();
  return resolved || "#888888";
}

/**
 * Read the colours the map uses from the tokens.
 * @returns {{text: string, muted: string, border: string, brand: string, surface: string, classes: string[]}} the colours.
 */
export function readPalette() {
  const style = getComputedStyle(document.documentElement);
  return {
    text: readToken(style, "--text"),
    muted: readToken(style, "--text-2"),
    border: readToken(style, "--border-strong"),
    brand: readToken(style, "--selected"),
    surface: readToken(style, "--surface"),
    classes: Array.from({ length: PALETTE_SIZE }, (_, index) => readToken(style, `--class-${index + 1}`)),
  };
}

/**
 * Give a stable index for a text (a task or a group id), to pick a colour from the palette.
 * @param {string} text - the text.
 * @returns {number} a non-negative integer.
 */
function hashOf(text) {
  let hash = 0;
  for (const character of text) {
    hash = (hash * 31 + character.codePointAt(0)) % 100003;
  }
  return hash;
}

/**
 * Colour every point by the chosen option.
 * @param {Object} data - the map answer.
 * @param {string} mode - `class`, `task`, `role` or `group`.
 * @param {Array<{id: string, name: string, color: string}>} classes - the classes of the project.
 * @param {Object} palette - the colours of the tokens.
 * @returns {{colors: string[], hollow: boolean[], legend: Array<{text: string, color: string, hollow: boolean}>}} what
 *   to draw. An entry is hollow when all its points are kept to measure (drawn as rings); when rings share an entry
 *   with filled dots (by task or copies), one more hollow entry names them. The legend lists the classes (in the
 *   order of the project), the tasks or the copies first, then the images kept to measure, then those with none.
 */
export function colorPoints(data, mode, classes, palette) {
  const legend = new Map();
  const colors = [];
  const hollow = [];
  for (let i = 0; i < data.ids.length; i += 1) {
    const measure = data.role[i] === "measure";
    let color = palette.muted;
    let key = t(mode === "group" ? "ui.curation.map.no_copies" : "ui.curation.map.none");
    let rank = NONE_RANK;
    if (mode === "class" && data.label[i]) {
      const at = classes.findIndex((item) => item.id === data.label[i]);
      color = classes[at]?.color ?? palette.brand;
      key = classes[at]?.name ?? data.label[i];
      rank = at < 0 ? classes.length : at;
    } else if (mode === "class" && measure) {
      key = t("ui.curation.role.measure");  // its class stays hidden: it is not an image without one
      rank = KEPT_RANK;
    } else if (mode === "task" && data.task[i] !== null) {
      color = palette.classes[data.task[i] % palette.classes.length];
      key = t("ui.curation.map.task", { id: data.task[i] });
      rank = data.task[i];
    } else if (mode === "role") {
      color = data.role[i] === "taught" ? palette.brand : data.role[i] === "in_progress" ? palette.classes[1] : palette.muted;
      key = t(ROLE_KEYS[data.role[i]] ?? "ui.curation.role.unlabeled");
      rank = roleRank(data.role[i]);
    } else if (mode === "group" && data.group[i]) {
      color = palette.classes[hashOf(data.group[i]) % palette.classes.length];
      key = t("ui.curation.map.copies");
      rank = 0;
    }
    colors.push(color);
    hollow.push(measure);
    const entry = legend.get(key) ?? { text: key, color, hollow: measure, rings: false, rank };
    entry.hollow &&= measure;
    entry.rings ||= measure;
    legend.set(key, entry);
  }
  const entries = [...legend.values()];
  const measureText = t("ui.curation.role.measure");
  if (entries.some((entry) => entry.rings && !entry.hollow) && !legend.has(measureText)) {
    entries.push({ text: measureText, color: palette.muted, hollow: true, rings: true, rank: KEPT_RANK });
  }
  entries.sort((a, b) => a.rank - b.rank);  // stable: names of the same rank keep the order they were met in
  return { colors, hollow, legend: entries.map(({ text, color, hollow: ring }) => ({ text, color, hollow: ring })) };
}

/**
 * Draw a closed shape on the canvas.
 * @param {CanvasRenderingContext2D} ctx - the canvas context.
 * @param {Array<[number, number]>} screen - the corners in canvas pixels.
 */
function tracePath(ctx, screen) {
  ctx.beginPath();
  screen.forEach(([x, y], index) => (index === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
  ctx.closePath();
}

/**
 * Fill and outline the current path with one colour, the fill see-through (any CSS colour works).
 * @param {CanvasRenderingContext2D} ctx - the canvas context.
 * @param {string} color - the colour.
 * @param {number} fill - how opaque the fill is, 0 to 1.
 * @param {number} line - how opaque the outline is, 0 to 1.
 */
function paintPath(ctx, color, fill, line) {
  ctx.fillStyle = color;
  ctx.strokeStyle = color;
  ctx.globalAlpha = fill;
  ctx.fill();
  ctx.globalAlpha = line;
  ctx.stroke();
  ctx.globalAlpha = 1;
}

/**
 * Give the radius of the dots: larger when the map has few points, so a small set stays easy to see and to click.
 * @param {number} count - the points on the map.
 * @returns {number} the radius in px.
 */
export function dotRadius(count) {
  if (count <= 50) {
    return 5;
  }
  return count <= 500 ? 4 : DOT;
}

/**
 * Choose where the number of a cluster goes: at the centre of its points when its plate fits inside their box with
 * a margin, else just right of the points, so a thin cluster or one of one or two images still shows its number.
 * @param {Array<[number, number]>} screen - the points of the cluster in canvas pixels.
 * @param {number} width - the width of the plate.
 * @param {number} height - the height of the plate.
 * @returns {{x: number, y: number}} the centre of the plate.
 */
export function clusterLabelSpot(screen, width, height) {
  const xs = screen.map(([x]) => x);
  const ys = screen.map(([, y]) => y);
  const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const middle = { x: (left + right) / 2, y: (top + bottom) / 2 };
  if (right - left >= width * 2 && bottom - top >= height * 2) {
    return middle;
  }
  return { x: right + 8 + width / 2, y: middle.y };
}

/**
 * Move the plate of a cluster number down, a line at a time, while it would cover a plate already drawn, so two
 * clusters that sit close never show one number over the other.
 * @param {Array<{x: number, y: number, w: number}>} placed - the plates drawn so far (centre and width); the new one
 *   is added.
 * @param {{x: number, y: number}} spot - the centre wanted.
 * @param {number} width - the width of the plate.
 * @returns {{x: number, y: number}} the centre to use.
 */
export function freePlate(placed, spot, width) {
  const free = { ...spot };
  const covers = (item) => Math.abs(item.x - free.x) < (item.w + width) / 2 + 2 && Math.abs(item.y - free.y) < LABEL_LINE + 2;
  for (let tries = 0; tries < placed.length + 1 && placed.some(covers); tries += 1) {
    free.y += LABEL_LINE + 2;
  }
  placed.push({ x: free.x, y: free.y, w: width });
  return free;
}

/**
 * Draw the outline of each cluster of three points or more.
 * @param {CanvasRenderingContext2D} ctx - the canvas context.
 * @param {Object} m - the map state.
 * @param {Object} palette - the colours.
 */
function drawClusters(ctx, m, palette) {
  ctx.lineWidth = 1;
  for (const [number, { points, hull }] of clusterShapes(m.data)) {
    if (points.length < 3) {
      continue;
    }
    const screen = hull.map(([x, y]) => toScreen(m.view, m.size, x, y));
    tracePath(ctx, screen);
    paintPath(ctx, m.focusCluster === number ? palette.brand : palette.muted, 0.12, m.focusCluster === number ? 1 : 0.5);
  }
}

/**
 * Draw the number of every cluster on a plate of the surface colour, above the points, so it reads on a thin
 * outline and for a cluster too small to have one; a plate that would cover another moves down.
 * @param {CanvasRenderingContext2D} ctx - the canvas context.
 * @param {Object} m - the map state.
 * @param {Object} palette - the colours.
 */
function drawClusterNumbers(ctx, m, palette) {
  ctx.font = "bold 12px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const placed = [];
  for (const [number, { hull }] of clusterShapes(m.data)) {
    const text = String(number + 1);
    const width = ctx.measureText(text).width + PLATE_PAD * 2;
    const screen = hull.map(([x, y]) => toScreen(m.view, m.size, x, y));  // the hull spans the box of the points
    const spot = freePlate(placed, clusterLabelSpot(screen, width, LABEL_LINE), width);
    ctx.fillStyle = palette.surface;
    ctx.strokeStyle = m.focusCluster === number ? palette.brand : palette.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.rect(spot.x - width / 2, spot.y - LABEL_LINE / 2, width, LABEL_LINE);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = palette.text;
    ctx.fillText(text, spot.x, spot.y + 1);
  }
  ctx.textAlign = "start";
  ctx.textBaseline = "alphabetic";
}

/**
 * Give the outline a region draws on the map now: its saved shape when it was drawn on this layout, else the
 * hull of its images.
 * @param {Object} region - the region.
 * @param {Object} m - the map state.
 * @returns {Array<[number, number]>} the outline in map units (empty when none of its images is on the map).
 */
export function outlineOf(region, m) {
  const shape = region.shape;
  if (region.fresh && shape.points.length >= 2) {
    return shape.kind === "box" ? [shape.points[0], [shape.points[1][0], shape.points[0][1]], shape.points[1], [shape.points[0][0], shape.points[1][1]]] : shape.points;
  }
  const held = new Set(region.ids);
  const inside = [];
  m.data.ids.forEach((id, index) => held.has(id) && inside.push([m.data.x[index], m.data.y[index]]));
  return convexHull(inside);
}

/**
 * Find a place for the name of a region that does not cover a name already drawn: it moves down a line at a time.
 * @param {Array<{x: number, y: number, w: number}>} placed - the names drawn so far (each the left, the baseline
 *   and the width); the new one is added.
 * @param {number} x - the left of the name.
 * @param {number} y - the baseline wanted.
 * @param {number} w - the width of the name.
 * @returns {number} the baseline to use.
 */
function freeBaseline(placed, x, y, w) {
  let baseline = Math.max(y, LABEL_LINE - 3);  // a name above the canvas would be cut
  const overlaps = (item) => x < item.x + item.w && item.x < x + w && Math.abs(item.y - baseline) < LABEL_LINE;
  for (let tries = 0; tries < placed.length + 1 && placed.some(overlaps); tries += 1) {
    baseline += LABEL_LINE;
  }
  placed.push({ x, y: baseline, w });
  return baseline;
}

/**
 * Draw the saved regions: a coloured outline, dashed when it is made from the images because the layout changed,
 * and the name on a plate of the surface colour, moved down when it would cover the name of another region.
 * @param {CanvasRenderingContext2D} ctx - the canvas context.
 * @param {Object} m - the map state.
 * @param {Object} palette - the colours of the theme.
 */
function drawRegions(ctx, m, palette) {
  const placed = [];
  for (const region of m.regions) {
    if (!m.visibleRegions.has(region.id)) {
      continue;
    }
    const outline = outlineOf(region, m);
    if (outline.length < 2) {
      continue;
    }
    const screen = outline.map(([x, y]) => toScreen(m.view, m.size, x, y));
    ctx.lineWidth = m.chosenRegions.has(region.id) ? 3 : 2;
    ctx.setLineDash(region.fresh ? [] : [6, 4]);
    tracePath(ctx, screen);
    paintPath(ctx, region.color, 0.15, 1);
    ctx.setLineDash([]);
    ctx.font = "bold 12px sans-serif";
    const x = screen[0][0] + 4;
    const width = ctx.measureText(region.name).width;
    const y = freeBaseline(placed, x, screen[0][1] - 4, width);
    ctx.fillStyle = palette.surface;
    ctx.fillRect(x - 2, y - LABEL_LINE + 3, width + 4, LABEL_LINE);
    ctx.fillStyle = region.color;
    ctx.fillText(region.name, x, y);
  }
}

/**
 * Trace many dots as one path, so a single fill or stroke draws them all.
 * @param {CanvasRenderingContext2D} ctx - the canvas context.
 * @param {Array<[number, number]>} spots - the centres in canvas pixels.
 * @param {number} radius - the radius of every dot.
 */
function traceDots(ctx, spots, radius) {
  ctx.beginPath();
  for (const [x, y] of spots) {
    ctx.moveTo(x + radius, y);
    ctx.arc(x, y, radius, 0, Math.PI * 2);
  }
}

/**
 * Sort the points on the canvas by how they are drawn: one group per colour and style (the hollow groups first, so
 * the filled dots stay on top), and the selected ones apart for their ring. Points off the canvas are left out.
 * @param {Object} m - the map state.
 * @param {{colors: string[], hollow: boolean[]}} paint - the colours.
 * @param {number} margin - how far off the canvas a point still counts, in px.
 * @returns {{groups: Array<Object>, rings: Array<[number, number]>}} the groups (`color`, `hollow`, `spots`) and
 *   the centres of the selected points.
 */
function dotGroups(m, paint, margin) {
  const groups = new Map();
  const rings = [];
  for (let i = 0; i < m.data.ids.length; i += 1) {
    const [x, y] = toScreen(m.view, m.size, m.data.x[i], m.data.y[i]);
    if (x < -margin || y < -margin || x > m.size.width + margin || y > m.size.height + margin) {
      continue;
    }
    const hollow = Boolean(paint.hollow[i]);
    const key = `${hollow ? "o" : "f"}${paint.colors[i]}`;
    if (!groups.has(key)) {
      groups.set(key, { color: paint.colors[i], hollow, spots: [] });
    }
    groups.get(key).spots.push([x, y]);
    if (m.selected.has(m.data.ids[i])) {
      rings.push([x, y]);
    }
  }
  const sorted = [...groups.values()].sort((a, b) => Number(b.hollow) - Number(a.hollow));
  return { groups: sorted, rings };
}

/**
 * Draw the points: one path per colour and style, and one for the rings of the selected points.
 * @param {CanvasRenderingContext2D} ctx - the canvas context.
 * @param {Object} m - the map state.
 * @param {{colors: string[], hollow: boolean[]}} paint - the colours.
 * @param {Object} palette - the tokens.
 */
function drawPoints(ctx, m, paint, palette) {
  const dot = dotRadius(m.data.ids.length);
  const { groups, rings } = dotGroups(m, paint, dot + RING_GAP + 2);
  ctx.lineWidth = 1.6;
  for (const group of groups) {
    traceDots(ctx, group.spots, dot);
    ctx.fillStyle = group.hollow ? palette.surface : group.color;
    ctx.fill();
    if (group.hollow) {
      ctx.strokeStyle = group.color;
      ctx.stroke();
    }
  }
  if (rings.length > 0) {
    traceDots(ctx, rings, dot + RING_GAP);
    ctx.strokeStyle = palette.text;
    ctx.stroke();
  }
}

/**
 * Draw one handle of a region being edited: the handle under the pointer is larger and has a ring, so the cursor
 * stays a crosshair.
 * @param {CanvasRenderingContext2D} ctx - the canvas context.
 * @param {number} x - screen x.
 * @param {number} y - screen y.
 * @param {boolean} hovered - whether the pointer is on it.
 * @param {Object} palette - the tokens.
 */
function drawHandle(ctx, x, y, hovered, palette) {
  const half = hovered ? HANDLE_HOVER : HANDLE;
  ctx.fillStyle = palette.surface;
  ctx.beginPath();
  ctx.rect(x - half, y - half, half * 2, half * 2);
  ctx.fill();
  ctx.stroke();
  if (hovered) {
    ctx.beginPath();
    ctx.arc(x, y, half + HANDLE_RING, 0, Math.PI * 2);
    ctx.stroke();
  }
}

/**
 * Draw the draft shape being drawn, and the handles of a region being edited.
 * @param {CanvasRenderingContext2D} ctx - the canvas context.
 * @param {Object} m - the map state.
 * @param {Object} palette - the tokens.
 */
function drawDraft(ctx, m, palette) {
  const shape = m.draft?.polygon ?? m.editing?.polygon ?? null;
  if (shape === null || shape.length < 2) {
    return;
  }
  const screen = shape.map(([x, y]) => toScreen(m.view, m.size, x, y));
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  tracePath(ctx, screen);
  paintPath(ctx, palette.brand, 0.12, 1);
  ctx.setLineDash([]);
  if (m.editing) {
    screen.forEach(([x, y], index) => drawHandle(ctx, x, y, index === m.handleHover, palette));
  }
}

/**
 * Draw the whole map.
 * @param {Object} m - the map state (`canvas`, `size`, `view`, `data`, `selected`, `regions`, `draft`, `editing`...).
 */
export function renderMap(m) {
  const ctx = m.canvas.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  m.canvas.width = Math.round(m.size.width * ratio);
  m.canvas.height = Math.round(m.size.height * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, m.size.width, m.size.height);
  if (m.data === null) {
    return;
  }
  const palette = readPalette();
  const paint = colorPoints(m.data, m.colorBy, m.classes, palette);
  m.legend = paint.legend;
  if (m.showClusters !== false) {
    drawClusters(ctx, m, palette);
  }
  drawRegions(ctx, m, palette);
  drawPoints(ctx, m, paint, palette);
  if (m.showClusters !== false) {
    drawClusterNumbers(ctx, m, palette);
  }
  drawDraft(ctx, m, palette);
}
