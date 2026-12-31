/**
 * The geometry checks on the Label screen of boxes, polygons and masks (docs/UX.md 4.1): a quiet strip under
 * the name line, above the image, that says, one at a time, what looks wrong with an object of the image on
 * screen (very small, almost the same as another, inside another of its class, cut by the edge, an outline that
 * crosses itself, a mask in many tiny bits), with the object outlined on the image. **Fix** selects the object in
 * the editor, **Ignore this** stops the
 * issues of that object for good (remembered per object, with Undo; **Show ignored** lists them
 * again, each with **Show again**), and the close button hides the strip for this image. The strip only
 * reads: it never blocks a save and never changes a label. The issues are read again after
 * each save of the image (`GET .../geometry-issues/{image}`, with the thresholds of the project Settings).
 *
 * The **Issues** chip beside "Check labels" shows only the images with an issue not ignored
 * (`geometry_issues=true` on the list; see `geometry-filter.js`).
 * @module components/geometry-strip
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { el, svg } from "../shell/dom.js";
import { formatDecimal, formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { showToast } from "../shell/toast.js";

/** How long the strip keeps its room while the next image and its issues are read (it hides after that). */
const WAIT_MS = 1500;

/** The sentence of each kind of issue, as the API names them (`labeling/checks/issues.py`). */
export const KIND_TEXT = {
  tiny: "ui.checks.kind.tiny",
  duplicate: "ui.checks.kind.duplicate",
  inside: "ui.checks.kind.inside",
  self_intersection: "ui.checks.kind.self_intersection",
  islands: "ui.checks.kind.islands",
};

/** The most digits a share is written with to tell it from its limit. */
const MAX_DIGITS = 6;

/** The toasts of an ignore replace each other. */
const IGNORE_GROUP = "geometry-ignore";

/**
 * Write a share of the image as a percent that still shows a very small one ("0.004%").
 * @param {number} share - the share, 0 to 1.
 * @returns {string} the percent.
 */
export function shareText(share) {
  const percent = share * 100;
  return percent >= 1 ? formatPercent(share) : `${formatDecimal(percent, percent >= 0.01 ? 2 : 4)}%`;
}

/**
 * Write the share of a very small object so that it reads under its limit: more digits while rounding
 * would make the two equal ("0.046%" under "0.05%", not "0.05%" twice).
 * @param {number} area - the share of the object, 0 to 1.
 * @param {number} limit - the smallest share allowed, 0 to 1.
 * @returns {string} the percent.
 */
export function areaUnderLimit(area, limit) {
  const percent = area * 100;
  if (area >= limit || percent >= 1) {
    return shareText(area);
  }
  let digits = percent >= 0.01 ? 2 : 4;
  while (digits < MAX_DIGITS && Number(percent.toFixed(digits)) >= limit * 100) {
    digits += 1;
  }
  return `${formatDecimal(percent, digits)}%`;
}

/**
 * Give the parameters of the sentence of an issue (the numbers behind it, in words).
 * @param {{kind: string, values: Object}} issue - the issue.
 * @param {Function} nameOf - gives "Bolt #3" for an object id.
 * @returns {Object<string, string>} the parameters.
 */
function issueParams(issue, nameOf) {
  const values = issue.values ?? {};
  const params = { name: nameOf(issue.object_id) };
  if (issue.kind === "tiny") {
    const limit = values.min_area ?? 0;
    return { ...params, area: areaUnderLimit(values.area ?? 0, limit), limit: shareText(limit) };
  }
  if (issue.kind === "duplicate") {
    return { ...params, other: nameOf(values.other), iou: formatDecimal(values.iou ?? 0, 2) };
  }
  if (issue.kind === "inside") {
    return { ...params, other: nameOf(values.other) };
  }
  if (issue.kind === "islands") {
    return { ...params, tiny: formatNumber(values.tiny ?? 0), pixels: formatNumber(values.min_pixels ?? 0) };
  }
  return params;
}

/**
 * Give the objects an issue is about: its object and, for a pair, the other one.
 * @param {{object_id: string, values?: Object}} issue - the issue.
 * @returns {string[]} the object ids.
 */
function objectsOf(issue) {
  const other = issue.values?.other;
  return typeof other === "string" && other !== "" ? [issue.object_id, other] : [issue.object_id];
}

/**
 * Build the strip under the editor and the layer that outlines the objects, and keep them on the screen.
 * @param {Object} s - the state of the screen (`createState`; the canvas and the editor are built).
 */
export function buildGeometryStrip(s) {
  const g = { imageId: null, issues: [], ignored: [], index: 0, hidden: new Set(), serial: 0, busy: false };
  g.past = false;  // true while the strip walks the ignored issues of the image
  g.icon = icon("geometry");
  g.text = el("p", { class: "geo-text" });
  g.count = el("span", { class: "geo-count num", "aria-live": "off" });
  g.next = el("button", { type: "button", class: "btn btn-ghost btn-icon geo-next", onclick: () => step(s) }, icon("open"));
  g.fix = el("button", { type: "button", class: "btn btn-secondary btn-sm geo-fix", onclick: () => fixIssue(s) });
  g.ignore = el("button", { type: "button", class: "btn btn-ghost btn-sm geo-ignore", onclick: () => ignoreIssue(s) });
  g.toggle = el("button", { type: "button", class: "btn btn-ghost btn-sm geo-toggle" });
  g.toggle.addEventListener("click", () => togglePast(s));
  g.close = el("button", { type: "button", class: "btn btn-ghost btn-icon geo-close", onclick: () => hideForImage(s) }, icon("close"));
  g.element = el(
    "section",
    { class: "geo-strip", role: "status", hidden: true },
    g.icon,
    g.text,
    el("div", { class: "geo-actions" }, g.count, g.next, g.fix, g.ignore, g.toggle, g.close),
  );
  g.surface = el("div", { class: "er-surface geo-surface", "aria-hidden": "true" });
  s.canvas.layer("errors").append(g.surface);
  s.q(".label-stage-top").append(g.element);  // a strip under the name line: it never covers an object of the image
  s.geometry = g;
  paintGeometryWords(s);
}

/**
 * Write the names of the buttons (after a change of language too).
 * @param {Object} s - the state of the screen.
 */
export function paintGeometryWords(s) {
  const g = s.geometry;
  if (!g) {
    return;
  }
  g.element.setAttribute("aria-label", t("ui.checks.strip"));
  g.fix.textContent = t("ui.checks.fix");
  g.fix.title = t("ui.checks.fix_hint");
  for (const [button, key] of [[g.next, "ui.checks.next"], [g.close, "ui.checks.hide"]]) {
    button.title = t(key);
    button.setAttribute("aria-label", t(key));
  }
  paintGeometry(s);
}

/**
 * Read the issues of an image and show them (an image just opened, or saved again).
 * @param {Object} s - the state of the screen.
 * @param {string|null} imageId - the image on screen, or null for none.
 * @returns {Promise<void>} resolves when they are drawn (a failed read shows nothing: the checks only help).
 */
export async function readIssues(s, imageId) {
  const g = s.geometry;
  if (!g) {
    return;
  }
  const kept = g.imageId === imageId ? keyOf(g.issues[g.index]) : null;
  if (g.imageId !== imageId) {
    // another image: the strip keeps its room until its issues and objects are read, so the image does not jump
    g.waitUntil = g.imageId !== null && g.shownFor === g.imageId ? Date.now() + WAIT_MS : 0;
    g.read = null;
    // the issues of the image before are not about this one (object ids repeat from image to image)
    g.issues = [];
    g.ignored = [];
  }
  g.imageId = imageId;
  const mine = ++g.serial;
  if (imageId === null) {
    g.issues = [];
    paintGeometry(s);
    return;
  }
  let issues = [];
  try {
    issues = (await api(`${s.base}/geometry-issues/${encodeURIComponent(imageId)}`, { quiet: true })).issues;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
  if (mine !== g.serial || s.signal.aborted) {
    return;
  }
  g.issues = issues.filter((item) => !item.ignored);
  g.ignored = issues.filter((item) => item.ignored);
  g.read = imageId;
  g.index = Math.max(0, g.issues.findIndex((item) => keyOf(item) === kept));
  paintGeometry(s);
}

/**
 * Give a key that tells an issue apart from the others of its image.
 * @param {{object_id: string, kind: string}|undefined} issue - the issue.
 * @returns {string|null} the key.
 */
function keyOf(issue) {
  return issue ? `${issue.object_id}:${issue.kind}` : null;
}

/**
 * Name an object as the Shapes tab does: its class and its place in the list ("Bolt #3").
 * @param {Object} s - the state of the screen (`editor`, `byId`).
 * @param {string} id - the object id.
 * @returns {string} the name.
 */
function nameOf(s, id) {
  const boxes = s.editor.boxes();
  const index = boxes.findIndex((box) => box.id === id);
  if (index === -1) {
    return t("ui.boxes.shapes.number", { number: "?" });
  }
  const name = s.byId.get(boxes[index].class_id)?.name ?? boxes[index].class_id;
  return `${name} ${t("ui.boxes.shapes.number", { number: index + 1 })}`;
}

/**
 * Tell whether an issue is about an object on the image and of a kind the strip can say.
 * @param {Object} s - the state of the screen.
 * @param {{object_id: string, kind: string}} issue - the issue.
 * @returns {boolean} true when the strip can show it.
 */
function onScreen(s, issue) {
  return issue.kind in KIND_TEXT && s.editor.boxes().some((box) => box.id === issue.object_id);
}

/**
 * Draw the strip and the outline from the issues read: hidden with no issue, while the editor has not the objects
 * yet, or once the person closed it for this image. With only ignored issues left it says how many,
 * quietly, with Show ignored; there each one has Show again.
 * @param {Object} s - the state of the screen.
 */
export function paintGeometry(s) {
  const g = s.geometry;
  if (!g) {
    return;
  }
  const open = g.issues.filter((item) => onScreen(s, item));
  const past = g.ignored.filter((item) => onScreen(s, item));
  g.past = g.past && past.length > 0;
  const shown = g.past ? past : open;
  g.index = Math.min(g.index, Math.max(shown.length - 1, 0));
  const issue = shown[g.index];
  const hide = (open.length === 0 && past.length === 0) || g.hidden.has(g.imageId);
  const wait = hide && waiting(s);
  g.element.hidden = hide && !wait;
  g.element.classList.toggle("is-waiting", wait);
  g.shown = shown;
  g.shownFor = hide ? g.shownFor : g.imageId;
  if (hide) {
    g.surface.replaceChildren();
    return;
  }
  g.element.classList.toggle("is-quiet", !issue);
  g.text.textContent = issue
    ? t(KIND_TEXT[issue.kind], issueParams(issue, (id) => nameOf(s, id)))
    : t("ui.checks.only_ignored", { count: past.length });
  g.count.textContent = t("ui.checks.count", { index: formatNumber(g.index + 1), total: formatNumber(shown.length) });
  g.count.hidden = shown.length < 2;
  g.next.hidden = shown.length < 2;
  g.fix.hidden = !issue || g.past;
  g.fix.disabled = g.busy;
  g.ignore.hidden = !issue;
  g.ignore.disabled = g.busy;
  g.ignore.textContent = t(g.past ? "ui.checks.unignore" : "ui.checks.ignore");
  g.ignore.title = t(g.past ? "ui.checks.unignore_hint" : "ui.checks.ignore_hint");
  g.toggle.hidden = past.length === 0;
  g.toggle.textContent = t(g.past ? "ui.checks.show_open" : "ui.checks.show_ignored", { count: past.length });
  g.toggle.setAttribute("aria-pressed", String(g.past));
  if (issue) {
    outline(s, issue);
  } else {
    g.surface.replaceChildren();
  }
}

/**
 * Tell whether the strip keeps its room, empty, for a moment after another image was opened: its issues are not
 * read yet, or they are and the objects they name are not on screen yet. Hiding it and showing it again would
 * make the image grow and shrink back. Past `WAIT_MS` it hides anyway (it is drawn again then).
 * @param {Object} s - the state of the screen.
 * @returns {boolean} true while it waits.
 */
function waiting(s) {
  const g = s.geometry;
  const left = (g.waitUntil ?? 0) - Date.now();
  if (left <= 0 || g.hidden.has(g.imageId)) {
    g.waitUntil = 0;
    return false;
  }
  const objects = new Set(s.editor.boxes().map((box) => box.id));
  const pending = [...g.issues, ...g.ignored].some((item) => !objects.has(item.object_id));
  if (g.read === g.imageId && !(pending && objects.size === 0)) {
    g.waitUntil = 0;
    return false;
  }
  window.clearTimeout(g.waitTimer);
  g.waitTimer = window.setTimeout(() => paintGeometry(s), left);
  return true;
}

/**
 * Walk the ignored issues of the image instead of the open ones, or back (each ignored one has Show again).
 * @param {Object} s - the state of the screen.
 */
function togglePast(s) {
  const g = s.geometry;
  g.past = !g.past;
  g.index = 0;
  paintGeometry(s);
}

/** The side of the box a polygon is drawn in, in units of its path (the box is stretched to the object). */
const MARK_UNITS = 1000;

/**
 * Build the mark of one object of an issue: a box gets a frame; a polygon its own contour, so it does not read as a
 * box; a mask, whose contour is a picture, four corners around it.
 * @param {{bbox: number[], kind?: string, points?: number[][]}} shape - the box or the shape.
 * @param {boolean} other - true for the other object of a pair (dashed).
 * @returns {HTMLElement} the mark, placed on the object.
 */
export function markOf(shape, other) {
  const [x, y, w, h] = shape.bbox;
  const style = `left:${x * 100}%;top:${y * 100}%;width:${w * 100}%;height:${h * 100}%`;
  const extra = other ? " geo-box-other" : "";
  if (shape.kind === "mask") {
    return el("div", { class: `geo-box geo-corners${extra}`, style });
  }
  if (shape.kind !== "polygon" || !Array.isArray(shape.points)) {
    return el("div", { class: `geo-box${extra}`, style });
  }
  const unit = (value, start, size) => Math.round(((value - start) / Math.max(size, 1e-9)) * MARK_UNITS * 10) / 10;
  const d = `${shape.points.map(([px, py], at) => `${at === 0 ? "M" : "L"}${unit(px, x, w)} ${unit(py, y, h)}`).join("")}Z`;
  const drawing = svg("svg", { class: "geo-contour", viewBox: `0 0 ${MARK_UNITS} ${MARK_UNITS}`, preserveAspectRatio: "none" });
  drawing.append(svg("path", { class: "geo-halo", d }), svg("path", { class: "geo-line", d }));
  return el("div", { class: `geo-shape${extra}`, style }, drawing);
}

/**
 * Outline the objects of an issue on the image (its object solid, the other one of a pair dashed).
 * @param {Object} s - the state of the screen.
 * @param {Object} issue - the issue.
 */
function outline(s, issue) {
  const boxes = new Map(s.editor.boxes().map((box) => [box.id, box]));
  s.geometry.surface.replaceChildren(...objectsOf(issue).filter((id) => boxes.has(id)).map((id, place) => markOf(boxes.get(id), place > 0)));
}

/**
 * Show the next issue of the image (after the last, the first); on a zoomed image the view moves to its object.
 * @param {Object} s - the state of the screen.
 */
function step(s) {
  const g = s.geometry;
  g.index = (g.index + 1) % Math.max(g.shown.length, 1);
  paintGeometry(s);
  const object = s.editor.boxes().find((box) => box.id === g.shown[g.index]?.object_id);
  if (object && s.canvas.zoom() > 1) {
    s.canvas.frame(object.bbox);
  }
}

/**
 * Fix: select the object of the issue in the editor (with the Select tool), so it can be moved, resized or deleted.
 * @param {Object} s - the state of the screen.
 */
function fixIssue(s) {
  const issue = s.geometry.shown[s.geometry.index];
  if (!issue) {
    return;
  }
  s.onGeometryFix?.(issue.object_id);
}

/**
 * Hide the strip for the image on screen (the next image shows its own issues).
 * @param {Object} s - the state of the screen.
 */
function hideForImage(s) {
  s.geometry.hidden.add(s.geometry.imageId);
  paintGeometry(s);
  s.canvas.element.focus({ preventScroll: true });
}

/**
 * Ignore this: remember that the issues of the object are fine, with Undo on a toast; on an ignored
 * issue, Show again takes the ignore back. The label does not change.
 * @param {Object} s - the state of the screen.
 * @returns {Promise<void>} resolves when the API has answered.
 */
async function ignoreIssue(s) {
  const g = s.geometry;
  const issue = g.shown[g.index];
  if (!issue || g.busy) {
    return;
  }
  const body = { image_id: g.imageId, object_id: issue.object_id };
  const name = nameOf(s, issue.object_id);
  if (g.past) {
    await sendIgnore(s, "unignore", body);
    return;
  }
  if (!(await sendIgnore(s, "ignore", body))) {
    return;
  }
  showToast(t("ui.checks.ignored", { name }), {
    kind: "ok",
    group: IGNORE_GROUP,
    actionLabel: t("ui.label.undo"),
    onAction: () => sendIgnore(s, "unignore", body),
  });
}

/**
 * Send an ignore (or take it back) and read the issues of the image again.
 * @param {Object} s - the state of the screen.
 * @param {"ignore"|"unignore"} kind - what to send.
 * @param {{image_id: string, object_id: string}} body - the object.
 * @returns {Promise<boolean>} true when the server kept it.
 */
async function sendIgnore(s, kind, body) {
  const g = s.geometry;
  g.busy = true;
  paintGeometry(s);
  try {
    await api(`${s.base}/geometry-issues/${kind}`, { method: "POST", body, quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(`${t("ui.checks.not_saved")} ${errorText(error)}`, { kind: "error" });
    return false;
  } finally {
    g.busy = false;
    paintGeometry(s);
  }
  s.onGeometryChange?.();
  if (g.imageId === body.image_id) {
    await readIssues(s, body.image_id);
  }
  return true;
}
