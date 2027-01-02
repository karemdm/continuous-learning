/**
 * The errors view of a version of boxes in Evaluate (read only): the images of the reference where the version went
 * wrong, worst first, and a viewer with the reference boxes and the boxes of the model side by side (or overlaid).
 * Every error says its kind with an icon and a word (Extra box, Duplicate, Wrong class, Poor fit, Missed), never with
 * colour alone. The score slider only looks: the saved threshold does not change, and nothing here makes an example,
 * a label or a threshold. Keys: J/K or the arrows go to the next and previous image, 1 to 5 toggle the kinds, H
 * held hides the boxes (the letters and digits are declared in `shell/key-catalog.js`, so Settings can change them).
 * @module components/boxes/box-errors
 */

import { api, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatDecimal, formatNumber } from "../../shell/format.js";
import { hotkeyLabel, isHotkey, isPlainPress } from "../../shell/hotkeys.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { classOf } from "../class-chip.js";

/** The kinds of error, in the order of their keys 1 to 5. */
export const KINDS = ["extra", "duplicate", "wrong_class", "poor_fit", "missed"];
/** The arrows and the image they move to. */
const ARROW_STEPS = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
/** The images read per page. */
const PAGE = 50;
/** Where the person said they read the strip about looking at the reference. */
const SEEN_KEY = "box_errors_seen";
const SVG = "http://www.w3.org/2000/svg";
/** The glyph of each kind (24 x 24, stroked): a square with a plus, two squares, a tag with a swap, a square
 * with an offset corner, a dashed square with a minus. */
const GLYPHS = {
  extra: ["M4 4h12v12H4z", "M19 15v6M16 18h6"],
  duplicate: ["M3 7h11v11H3z", "M8 3h11v11"],
  wrong_class: ["M3 12l7-7h9v9l-7 7z", "M14 9h-4M10 9l2-2M10 15h4M14 15l-2 2"],
  poor_fit: ["M3 3h12v12H3z", "M9 9h12v12H9z"],
  missed: ["M4 4h14v14H4z", "M8 11h6"],
};

/**
 * Build the query of a page of errors.
 * @param {{threshold: number|null, classId: string, kinds: Set<string>, sort: string, offset: number}} state - the
 *   filters.
 * @returns {string} the query string, without the `?`.
 */
export function errorsQuery(state) {
  const query = new URLSearchParams();
  if (state.threshold !== null) {
    query.set("threshold", String(state.threshold));
  }
  if (state.classId) {
    query.append("class_id", state.classId);
  }
  if (state.kinds.size < KINDS.length) {
    for (const kind of KINDS.filter((item) => state.kinds.has(item))) {
      query.append("kind", kind);
    }
  }
  query.set("sort", state.sort);
  query.set("offset", String(state.offset));
  query.set("limit", String(PAGE));
  return query.toString();
}

/**
 * Write the counts of an image as a short line.
 * @param {Object<string, number>} counts - the errors of the image by kind.
 * @returns {Array<{kind: string, count: number}>} the kinds it has, in order (the words come from `t`).
 */
export function countParts(counts) {
  return KINDS.filter((kind) => (counts?.[kind] ?? 0) > 0).map((kind) => ({ kind, count: counts[kind] }));
}

/**
 * Give the step of a key press: the next image (J or the right and down arrows) or the previous one (K, left, up).
 * @param {KeyboardEvent} event - the key press.
 * @returns {number|undefined} 1 or -1, or undefined for a key that does not move.
 */
function stepOf(event) {
  if (isHotkey("errors.next", event)) {
    return 1;
  }
  if (isHotkey("errors.previous", event)) {
    return -1;
  }
  return isPlainPress(event) ? ARROW_STEPS[event.key] : undefined;
}

/**
 * Give the image a key moves to.
 * @param {number} count - the images listed.
 * @param {number} at - the image open.
 * @param {KeyboardEvent} event - the key pressed.
 * @returns {number|null} the position to open, or null for a key that does not move.
 */
export function moveWithKey(count, at, event) {
  const step = stepOf(event);
  if (step === undefined || count === 0) {
    return null;
  }
  return Math.min(count - 1, Math.max(0, at + step));
}

/**
 * Make the glyph of a kind.
 * @param {string} kind - the kind.
 * @returns {SVGElement} the glyph (decoration: the word goes with it).
 */
export function kindGlyph(kind) {
  const root = document.createElementNS(SVG, "svg");
  for (const [name, value] of Object.entries({ class: "icon kind-glyph", viewBox: "0 0 24 24", "aria-hidden": "true", focusable: "false" })) {
    root.setAttribute(name, value);
  }
  for (const path of GLYPHS[kind] ?? []) {
    const node = document.createElementNS(SVG, "path");
    node.setAttribute("d", path);
    if (kind === "missed" && path.startsWith("M4")) {
      node.setAttribute("stroke-dasharray", "3 2");
    }
    root.append(node);
  }
  return root;
}

/**
 * Make the word of a kind with its glyph.
 * @param {string} kind - the kind.
 * @param {number|null} [count] - a count to add, or null.
 * @returns {HTMLElement} the label.
 */
function kindLabel(kind, count = null) {
  return el("span", { class: `kind kind-${kind}` }, kindGlyph(kind), el("span", { text: count === null ? t(`ui.evaluate.errors.kind.${kind}`) : t("ui.evaluate.errors.kind_count", { kind: t(`ui.evaluate.errors.kind.${kind}`), n: formatNumber(count) }) }));
}

/**
 * Draw the boxes of one side on an image.
 * @param {string} imageId - the image.
 * @param {Array<Object>} boxes - the boxes (`class`, `bbox` in 0..1, and `level` for the model).
 * @param {string} side - `reference`, `model` or `overlay`.
 * @param {Object} row - the image of the page (its `errors`, to mark the boxes in error).
 * @param {Array<Object>} classes - the classes of the type.
 * @returns {HTMLElement} the stage: the image and an SVG of the boxes over it.
 */
function drawStage(imageId, boxes, side, row, classes) {
  const layer = document.createElementNS(SVG, "svg");
  layer.setAttribute("class", "errors-layer");
  layer.setAttribute("viewBox", "0 0 1 1");
  layer.setAttribute("preserveAspectRatio", "none");
  layer.setAttribute("aria-hidden", "true");
  const wrong = new Set(row.errors.flatMap((error) => [error.prediction !== undefined ? `model:${error.prediction}` : null, error.reference !== undefined ? `reference:${error.reference}` : null]).filter(Boolean));
  for (const [kind, list] of boxes) {
    list.forEach((box, index) => {
      const [x, y, w, h] = box.bbox;
      const rect = document.createElementNS(SVG, "rect");
      for (const [name, value] of Object.entries({ x, y, width: w, height: h, class: `errors-box errors-box-${kind}${wrong.has(`${kind}:${index}`) ? "" : " errors-box-matched"}`, "vector-effect": "non-scaling-stroke" })) {
        rect.setAttribute(name, String(value));
      }
      layer.append(rect);
    });
  }
  const labels = el("ol", { class: "sr-only" }, ...boxes.flatMap(([kind, list]) => list.map((box) => el("li", { text: `${t(`ui.evaluate.errors.side.${kind}`)}: ${classOf(classes, box.class).name}${box.level ? ` (${t(`ui.learn.level.${box.level}`)})` : ""}` }))));
  const image = el("img", { src: `/api/images/${imageId}/view`, alt: "", decoding: "async" });
  const stage = el("div", { class: `errors-stage errors-stage-${side}` }, image, layer, labels);
  image.addEventListener("load", () => stage.style.setProperty("--ratio", `${image.naturalWidth} / ${image.naturalHeight}`), { once: true });
  return stage;
}

/**
 * Write one error of an image in words.
 * @param {Object} error - the error (`kind`, `class`, `truth`).
 * @param {Array<Object>} classes - the classes of the type.
 * @returns {HTMLElement} the item.
 */
function errorItem(error, classes) {
  const name = classOf(classes, error.class).name;
  const text = error.kind === "wrong_class" ? t("ui.evaluate.errors.said", { said: name, truth: classOf(classes, error.truth).name }) : name;
  return el("li", { class: "errors-item" }, kindLabel(error.kind), el("span", { class: "muted", text }));
}

/**
 * Hide the strip that says the errors are recorded, for good.
 * @param {Object} s - the state of the view.
 */
function gotIt(s) {
  writeSetting(SEEN_KEY, "1");
  s.strip.hidden = true;
}

/**
 * Build the filters of the view: the kinds, the class, the order and the threshold.
 * @param {Object} s - the state of the view.
 * @returns {HTMLElement} the filters.
 */
function buildFilters(s) {
  const number = s.number;
  s.kindBar = el("div", { class: "errors-kinds", role: "group", "aria-label": t("ui.evaluate.errors.kinds") });
  s.classSelect = el("select", { class: "input", id: `errors-class-${number}`, onchange: () => reload(s, { classId: s.classSelect.value }) }, el("option", { value: "", text: t("ui.evaluate.errors.all_classes") }), ...s.classes.map((item) => el("option", { value: item.id, text: item.name })));
  s.classSelect.value = s.query.classId;
  s.sortSelect = el("select", { class: "input", id: `errors-sort-${number}`, onchange: () => reload(s, { sort: s.sortSelect.value }) }, ...["worst", "missed", "extra"].map((sort) => el("option", { value: sort, text: t(`ui.evaluate.errors.sort.${sort}`) })));
  s.sliderValue = el("output", { class: "mono", for: `errors-threshold-${number}` });
  s.slider = el("input", { type: "range", id: `errors-threshold-${number}`, min: "0", max: "1", step: "0.05", "aria-describedby": `errors-threshold-help-${number}` });
  s.slider.addEventListener("input", () => (s.sliderValue.textContent = formatDecimal(Number(s.slider.value))));
  s.slider.addEventListener("change", () => reload(s, { threshold: Number(s.slider.value) }));
  return el("div", { class: "errors-filters" }, s.kindBar, el("div", { class: "field" }, el("label", { class: "field-label", for: s.classSelect.id, text: t("ui.evaluate.class") }), s.classSelect), el("div", { class: "field" }, el("label", { class: "field-label", for: s.sortSelect.id, text: t("ui.evaluate.errors.sort_label") }), s.sortSelect), el("div", { class: "field errors-slider" }, el("label", { class: "field-label", for: s.slider.id }, el("span", { text: t("ui.evaluate.errors.threshold") }), s.sliderValue), s.slider, el("p", { class: "muted field-help", id: `errors-threshold-help-${number}`, text: t("ui.evaluate.errors.looking_only") })));
}

/**
 * Build the state of the view: what it shows, the query, the page read and the elements.
 * @param {Object} options - what it shows (see `createBoxErrors`).
 * @returns {Object} the state.
 */
function createState(options) {
  const number = options.number;
  const s = { ...options, query: { threshold: null, saved: null, classId: options.classId, kinds: new Set(KINDS), sort: "worst", offset: 0, mode: "side", hidden: false }, rows: [], total: 0, at: 0, asked: 0 };
  const summary = el("p", { class: "errors-summary", text: t("ui.evaluate.errors.summary") });
  s.strip = el("div", { class: "notice notice-info errors-strip", hidden: readSetting(SEEN_KEY, "") === "1" }, el("p", { text: t("ui.evaluate.errors.recorded") }), el("button", { type: "button", class: "btn btn-ghost btn-sm", text: t("ui.evaluate.errors.got_it"), onclick: () => gotIt(s) }));
  s.filters = buildFilters(s);
  s.grid = el("ul", { class: "errors-grid", "aria-label": t("ui.evaluate.errors.images") });
  s.more = el("button", { type: "button", class: "btn btn-secondary btn-sm", hidden: true, text: t("ui.evaluate.errors.more"), onclick: () => load(s, true) });
  s.viewer = el("section", { class: "errors-viewer", tabindex: "-1", "aria-label": t("ui.evaluate.errors.viewer") });
  s.status = el("div", { class: "errors-status", role: "status" });
  s.body = el("div", { class: "errors-body" }, el("div", { class: "errors-list" }, s.grid, s.more), s.viewer);
  s.element = el("section", { class: "models-section errors", "aria-labelledby": `errors-title-${number}` }, el("h2", { id: `errors-title-${number}`, text: t("ui.evaluate.errors.title", { model: number }) }), summary, s.strip, s.filters, s.status, s.body);
  return s;
}

/**
 * Draw the kind toggles with their counts.
 * @param {Object} s - the state of the view.
 * @param {Object} counts - `counts_by_kind` of the page.
 */
function paintKinds(s, counts) {
  s.kindBar.replaceChildren(...KINDS.map((kind, index) => el("button", { type: "button", class: "chip errors-kind", "aria-pressed": String(s.query.kinds.has(kind)), "aria-keyshortcuts": hotkeyLabel(`errors.kind.${kind}`), onclick: () => toggle(s, kind) }, kindLabel(kind, counts?.[kind]?.boxes ?? 0))));
}

/**
 * Turn a kind on or off (one kind always stays on).
 * @param {Object} s - the state of the view.
 * @param {string} kind - the kind.
 */
function toggle(s, kind) {
  const next = new Set(s.query.kinds);
  if (next.has(kind) && next.size > 1) {
    next.delete(kind);
  } else {
    next.add(kind);
  }
  reload(s, { kinds: next });
}

/**
 * Draw the list of the images.
 * @param {Object} s - the state of the view.
 */
function paintGrid(s) {
  s.grid.replaceChildren(...s.rows.map((row, index) => el("li", {}, el("button", { type: "button", class: "errors-thumb", "aria-current": index === s.at ? "true" : null, onclick: () => show(s, index, true) }, el("img", { src: `/api/images/${row.image_id}/thumb`, alt: "", loading: "lazy", decoding: "async" }), el("span", { class: "errors-thumb-counts" }, ...countParts(row.counts).map((part) => el("span", { text: t("ui.evaluate.errors.count", { n: formatNumber(part.count), kind: t(`ui.evaluate.errors.short.${part.kind}`) }) })))))));
  s.more.hidden = s.rows.length >= s.total;
}

/**
 * Show the image of the viewer in another mode.
 * @param {Object} s - the state of the view.
 * @param {string} mode - "side", "reference", "model" or "overlay".
 */
function setMode(s, mode) {
  s.query.mode = mode;
  show(s, s.at, true);
}

/**
 * Draw the stages of an image in the mode chosen: side by side, one side, or one over the other.
 * @param {Object} s - the state of the view.
 * @param {Object} row - the image and its boxes.
 * @returns {Array<HTMLElement|null>} the figures.
 */
function stagesOf(s, row) {
  const reference = [["reference", row.reference]];
  const model = [["model", row.model]];
  const mode = s.query.mode;
  if (mode === "overlay") {
    return [el("figure", {}, el("figcaption", { text: t("ui.evaluate.errors.mode.overlay") }), drawStage(row.image_id, [...reference, ...model], "overlay", row, s.classes))];
  }
  return [mode !== "model" ? el("figure", { class: "errors-pane-reference" }, el("figcaption", { text: t("ui.evaluate.errors.side.reference") }), drawStage(row.image_id, reference, "reference", row, s.classes)) : null, mode !== "reference" ? el("figure", { class: "errors-pane-model" }, el("figcaption", { text: t("ui.evaluate.errors.side.model") }), drawStage(row.image_id, model, "model", row, s.classes)) : null];
}

/**
 * Open one image in the viewer.
 * @param {Object} s - the state of the view.
 * @param {number} index - its position in the list.
 * @param {boolean} [focus] - move the focus to the viewer.
 */
function show(s, index, focus = false) {
  s.at = index;
  paintGrid(s);
  const row = s.rows[index];
  if (!row) {
    s.viewer.replaceChildren();
    return;
  }
  const modes = [["side", "ui.evaluate.errors.mode.side"], ["reference", "ui.evaluate.errors.side.reference"], ["model", "ui.evaluate.errors.side.model"], ["overlay", "ui.evaluate.errors.mode.overlay"]];
  const segmented = el("div", { class: "segmented errors-modes", role: "group", "aria-label": t("ui.evaluate.errors.mode.label") }, ...modes.map(([mode, key]) => el("button", { type: "button", class: `errors-mode-${mode}`, "aria-pressed": String(s.query.mode === mode), text: t(key), onclick: () => setMode(s, mode) })));
  const nav = el("div", { class: "errors-nav" }, el("button", { type: "button", class: "btn btn-secondary", disabled: index === 0, onclick: () => show(s, index - 1, true) }, icon("back"), el("span", { text: t("ui.evaluate.errors.previous") })), el("span", { class: "muted", text: t("ui.evaluate.errors.position", { at: formatNumber(index + 1), total: formatNumber(s.total) }) }), el("button", { type: "button", class: "btn btn-secondary", disabled: index >= s.rows.length - 1, onclick: () => show(s, index + 1, true) }, el("span", { text: t("ui.evaluate.errors.next") }), icon("open")));
  const list = el("ul", { class: "errors-items", "aria-label": t("ui.evaluate.errors.of_image") }, ...row.errors.map((error) => errorItem(error, s.classes)));
  s.viewer.classList.toggle("errors-hide", s.query.hidden);
  s.viewer.replaceChildren(segmented, el("div", { class: `errors-stages errors-stages-${s.query.mode}` }, ...stagesOf(s, row).filter(Boolean)), list, nav, el("p", { class: "muted errors-keys", text: keysLine() }));
  if (focus) {
    s.viewer.focus({ preventScroll: false });
  }
}

/**
 * Draw a page of errors that was read.
 * @param {Object} s - the state of the view.
 * @param {Object} page - the answer of the errors route.
 * @param {boolean} append - add to the list (Show more) instead of starting again.
 */
function paintPage(s, page, append) {
  s.query.saved = page.saved_threshold;
  s.slider.min = String(page.saved_threshold);
  s.slider.value = String(page.threshold);
  s.sliderValue.textContent = formatDecimal(page.threshold);
  s.rows = append ? [...s.rows, ...page.images] : page.images;
  s.total = page.total;
  paintKinds(s, page.counts_by_kind);
  s.status.replaceChildren(s.total === 0 ? el("p", { class: "muted", text: t("ui.evaluate.errors.none") }) : el("p", { class: "muted", text: t("ui.evaluate.errors.total", { count: s.total, shown: formatNumber(s.total) }) }));
  s.body.hidden = s.total === 0;
  show(s, append ? s.at : 0);
}

/**
 * Say that a page could not be read: the errors are not kept for the version, or a failure to try again.
 * @param {Object} s - the state of the view.
 * @param {Error} error - why it failed.
 * @param {boolean} append - the read was Show more.
 */
function paintFailure(s, error, append) {
  s.body.hidden = true;
  if (error.code === "errors_not_available") {
    s.filters.hidden = true;
    s.status.replaceChildren(el("p", { class: "muted", text: t("ui.evaluate.errors.unavailable") }));
    return;
  }
  s.status.replaceChildren(el("p", { class: "field-error", text: `${t("ui.evaluate.errors.failed")} ${errorText(error)}` }), el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.retry"), onclick: () => load(s, append) }));
}

/**
 * Read a page of errors.
 * @param {Object} s - the state of the view.
 * @param {boolean} append - add to the list (Show more) instead of starting again.
 * @returns {Promise<void>} resolves when it is drawn.
 */
async function load(s, append) {
  const ticket = ++s.asked;
  s.query.offset = append ? s.rows.length : 0;
  s.status.replaceChildren(el("p", { class: "muted", text: t("ui.loading") }));
  try {
    const page = await api(`${s.base}/models/${s.number}/errors?${errorsQuery(s.query)}`, { quiet: true });
    if (ticket === s.asked) {
      paintPage(s, page, append);
    }
  } catch (error) {
    if (ticket === s.asked) {
      paintFailure(s, error, append);
    }
  }
}

/**
 * Change the filters and read the first page again.
 * @param {Object} s - the state of the view.
 * @param {Object} changes - the filters that changed.
 */
function reload(s, changes) {
  Object.assign(s.query, changes);
  load(s, false);
}

/**
 * Write the line of the keys of the viewer with the keys they have now.
 * @returns {string} the translated line.
 */
function keysLine() {
  const kinds = KINDS.map((kind) => hotkeyLabel(`errors.kind.${kind}`)).join(", ");
  return t("ui.evaluate.errors.keys", { previous: hotkeyLabel("errors.previous"), next: hotkeyLabel("errors.next"), kinds, hide: hotkeyLabel("errors.hide") });
}

/**
 * Hide or show the boxes of the viewer while H is held.
 * @param {Object} s - the state of the view.
 * @param {boolean} on - hide them.
 */
function holdHidden(s, on) {
  s.query.hidden = on;
  s.viewer.classList.toggle("errors-hide", on);
}

/**
 * Answer the keys of the view: the arrows move between images, 1 to 5 turn a kind on or off, H hides the boxes.
 * @param {Object} s - the state of the view.
 * @param {KeyboardEvent} event - the key.
 */
function onKey(s, event) {
  const next = moveWithKey(s.rows.length, s.at, event);
  if (next !== null) {
    event.preventDefault();
    show(s, next, true);
    return;
  }
  const kind = KINDS.find((name) => isHotkey(`errors.kind.${name}`, event));
  if (kind) {
    event.preventDefault();
    toggle(s, kind);
  } else if (isHotkey("errors.hide", event)) {
    holdHidden(s, true);
  }
}

/**
 * Show the boxes again when H is let go.
 * @param {Object} s - the state of the view.
 * @param {KeyboardEvent} event - the key.
 */
function onKeyUp(s, event) {
  if (isHotkey("errors.hide", event)) {
    holdHidden(s, false);
  }
}

/**
 * Create the errors view of a version.
 * @param {Object} options - what it shows.
 * @param {string} options.base - the type path of the API.
 * @param {number} options.number - the version.
 * @param {Array<Object>} options.classes - the classes of the type.
 * @param {string} [options.classId] - the class to start with ("" for all of them).
 * @returns {{element: HTMLElement, open: Function}} the section and a function that reads the first page.
 */
export function createBoxErrors({ base, number, classes, classId = "" }) {
  const s = createState({ base, number, classes, classId });
  s.element.addEventListener("keydown", (event) => onKey(s, event));
  s.element.addEventListener("keyup", (event) => onKeyUp(s, event));
  paintKinds(s, null);
  s.body.hidden = true;
  return { element: s.element, open: () => load(s, false) };
}
