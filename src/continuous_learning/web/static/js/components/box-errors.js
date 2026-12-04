/**
 * The errors view of a version of boxes in Evaluate (read only): the images of the reference where the version went
 * wrong, worst first, and a viewer with the reference boxes and the boxes of the model side by side (or overlaid).
 * Every error says its kind with an icon and a word (Extra box, Duplicate, Wrong class, Poor fit, Missed), never with
 * colour alone. The score slider only looks: the saved threshold does not change, and nothing here makes an example,
 * a label or a threshold. Keys: J/K or the arrows go to the previous and next image, 1 to 5 toggle the kinds, H
 * held hides the boxes.
 * @module components/box-errors
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { classOf } from "./evaluate-measure.js";

/** The kinds of error, in the order of their keys 1 to 5. */
export const KINDS = ["extra", "duplicate", "wrong_class", "poor_fit", "missed"];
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
 * Give the image a key moves to.
 * @param {number} count - the images listed.
 * @param {number} at - the image open.
 * @param {string} key - the key pressed.
 * @returns {number|null} the position to open, or null for a key that does not move.
 */
export function moveWithKey(count, at, key) {
  const step = { j: 1, J: 1, ArrowRight: 1, ArrowDown: 1, k: -1, K: -1, ArrowLeft: -1, ArrowUp: -1 }[key];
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
  const image = el("img", { src: `/api/images/${imageId}/file`, alt: "", decoding: "async" });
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
 * Create the errors view of a version.
 * @param {Object} options - what it shows.
 * @param {string} options.base - the type path of the API.
 * @param {number} options.number - the version.
 * @param {Array<Object>} options.classes - the classes of the type.
 * @param {string} [options.classId] - the class to start with ("" for all of them).
 * @returns {{element: HTMLElement, open: Function}} the section and a function that reads the first page.
 */
export function createBoxErrors({ base, number, classes, classId = "" }) {
  const state = { threshold: null, saved: null, classId, kinds: new Set(KINDS), sort: "worst", offset: 0, mode: "side", hidden: false };
  let rows = [];
  let total = 0;
  let at = 0;
  let asked = 0;
  const summary = el("p", { class: "errors-summary", text: t("ui.evaluate.errors.summary") });
  const seen = readSetting(SEEN_KEY, false);
  const strip = el("div", { class: "notice notice-info errors-strip", hidden: seen === true }, el("p", { text: t("ui.evaluate.errors.recorded") }), el("button", { type: "button", class: "btn btn-ghost btn-sm", text: t("ui.evaluate.errors.got_it"), onclick: () => {
    writeSetting(SEEN_KEY, true);
    strip.hidden = true;
  } }));
  const kindBar = el("div", { class: "errors-kinds", role: "group", "aria-label": t("ui.evaluate.errors.kinds") });
  const classSelect = el("select", { class: "input", id: `errors-class-${number}`, onchange: () => reload({ classId: classSelect.value }) }, el("option", { value: "", text: t("ui.evaluate.errors.all_classes") }), ...classes.map((item) => el("option", { value: item.id, text: item.name })));
  classSelect.value = classId;
  const sortSelect = el("select", { class: "input", id: `errors-sort-${number}`, onchange: () => reload({ sort: sortSelect.value }) }, ...["worst", "missed", "extra"].map((sort) => el("option", { value: sort, text: t(`ui.evaluate.errors.sort.${sort}`) })));
  const sliderValue = el("output", { class: "mono", for: `errors-threshold-${number}` });
  const slider = el("input", { type: "range", id: `errors-threshold-${number}`, min: "0", max: "1", step: "0.05", "aria-describedby": `errors-threshold-help-${number}` });
  slider.addEventListener("input", () => {
    sliderValue.textContent = formatDecimal(Number(slider.value));
  });
  slider.addEventListener("change", () => reload({ threshold: Number(slider.value) }));
  const filters = el("div", { class: "errors-filters" }, kindBar, el("div", { class: "field" }, el("label", { class: "field-label", for: classSelect.id, text: t("ui.evaluate.class") }), classSelect), el("div", { class: "field" }, el("label", { class: "field-label", for: sortSelect.id, text: t("ui.evaluate.errors.sort_label") }), sortSelect), el("div", { class: "field errors-slider" }, el("label", { class: "field-label", for: slider.id }, el("span", { text: t("ui.evaluate.errors.threshold") }), sliderValue), slider, el("p", { class: "muted field-help", id: `errors-threshold-help-${number}`, text: t("ui.evaluate.errors.looking_only") })));
  const grid = el("ul", { class: "errors-grid", "aria-label": t("ui.evaluate.errors.images") });
  const more = el("button", { type: "button", class: "btn btn-secondary btn-sm", hidden: true, text: t("ui.evaluate.errors.more"), onclick: () => load(true) });
  const viewer = el("section", { class: "errors-viewer", tabindex: "-1", "aria-label": t("ui.evaluate.errors.viewer") });
  const status = el("div", { class: "errors-status", role: "status" });
  const body = el("div", { class: "errors-body" }, el("div", { class: "errors-list" }, grid, more), viewer);
  const element = el("section", { class: "models-section errors", "aria-labelledby": `errors-title-${number}` }, el("h2", { id: `errors-title-${number}`, text: t("ui.evaluate.errors.title", { model: number }) }), summary, strip, filters, status, body);

  /**
   * Draw the kind toggles with their counts.
   * @param {Object} counts - `counts_by_kind` of the page.
   */
  function paintKinds(counts) {
    kindBar.replaceChildren(...KINDS.map((kind, index) => el("button", { type: "button", class: "chip errors-kind", "aria-pressed": String(state.kinds.has(kind)), "aria-keyshortcuts": String(index + 1), onclick: () => toggle(kind) }, kindLabel(kind, counts?.[kind]?.boxes ?? 0))));
  }

  /**
   * Turn a kind on or off (one kind always stays on).
   * @param {string} kind - the kind.
   */
  function toggle(kind) {
    const next = new Set(state.kinds);
    if (next.has(kind) && next.size > 1) {
      next.delete(kind);
    } else {
      next.add(kind);
    }
    reload({ kinds: next });
  }

  /**
   * Draw the list of the images.
   */
  function paintGrid() {
    grid.replaceChildren(...rows.map((row, index) => el("li", {}, el("button", { type: "button", class: "errors-thumb", "aria-current": index === at ? "true" : null, onclick: () => show(index, true) }, el("img", { src: `/api/images/${row.image_id}/thumb`, alt: "", loading: "lazy", decoding: "async" }), el("span", { class: "errors-thumb-counts" }, ...countParts(row.counts).map((part) => el("span", { text: t("ui.evaluate.errors.count", { n: formatNumber(part.count), kind: t(`ui.evaluate.errors.short.${part.kind}`) }) })))))));
    more.hidden = rows.length >= total;
  }

  /**
   * Open one image in the viewer.
   * @param {number} index - its position in the list.
   * @param {boolean} [focus] - move the focus to the viewer.
   */
  function show(index, focus = false) {
    at = index;
    paintGrid();
    const row = rows[index];
    if (!row) {
      viewer.replaceChildren();
      return;
    }
    const modes = [["side", "ui.evaluate.errors.mode.side"], ["reference", "ui.evaluate.errors.side.reference"], ["model", "ui.evaluate.errors.side.model"], ["overlay", "ui.evaluate.errors.mode.overlay"]];
    const segmented = el("div", { class: "segmented errors-modes", role: "group", "aria-label": t("ui.evaluate.errors.mode.label") }, ...modes.map(([mode, key]) => el("button", { type: "button", class: `errors-mode-${mode}`, "aria-pressed": String(state.mode === mode), text: t(key), onclick: () => {
      state.mode = mode;
      show(at, true);
    } })));
    const reference = [["reference", row.reference]];
    const model = [["model", row.model]];
    const stages = state.mode === "overlay" ? [el("figure", {}, el("figcaption", { text: t("ui.evaluate.errors.mode.overlay") }), drawStage(row.image_id, [...reference, ...model], "overlay", row, classes))] : [state.mode !== "model" ? el("figure", { class: "errors-pane-reference" }, el("figcaption", { text: t("ui.evaluate.errors.side.reference") }), drawStage(row.image_id, reference, "reference", row, classes)) : null, state.mode !== "reference" ? el("figure", { class: "errors-pane-model" }, el("figcaption", { text: t("ui.evaluate.errors.side.model") }), drawStage(row.image_id, model, "model", row, classes)) : null];
    const nav = el("div", { class: "errors-nav" }, el("button", { type: "button", class: "btn btn-secondary", disabled: index === 0, onclick: () => show(index - 1, true) }, icon("back"), el("span", { text: t("ui.evaluate.errors.previous") })), el("span", { class: "muted", text: t("ui.evaluate.errors.position", { at: formatNumber(index + 1), total: formatNumber(total) }) }), el("button", { type: "button", class: "btn btn-secondary", disabled: index >= rows.length - 1, onclick: () => show(index + 1, true) }, el("span", { text: t("ui.evaluate.errors.next") }), icon("open")));
    const list = el("ul", { class: "errors-items", "aria-label": t("ui.evaluate.errors.of_image") }, ...row.errors.map((error) => errorItem(error, classes)));
    viewer.classList.toggle("errors-hide", state.hidden);
    viewer.replaceChildren(segmented, el("div", { class: `errors-stages errors-stages-${state.mode}` }, ...stages.filter(Boolean)), list, nav, el("p", { class: "muted errors-keys", text: t("ui.evaluate.errors.keys") }));
    if (focus) {
      viewer.focus({ preventScroll: false });
    }
  }

  /**
   * Read a page of errors.
   * @param {boolean} append - add to the list (Show more) instead of starting again.
   * @returns {Promise<void>} resolves when it is drawn.
   */
  async function load(append) {
    const ticket = ++asked;
    state.offset = append ? rows.length : 0;
    status.replaceChildren(el("p", { class: "muted", text: t("ui.loading") }));
    try {
      const page = await api(`${base}/models/${number}/errors?${errorsQuery(state)}`, { quiet: true });
      if (ticket !== asked) {
        return;
      }
      state.saved = page.saved_threshold;
      slider.min = String(page.saved_threshold);
      slider.value = String(page.threshold);
      sliderValue.textContent = formatDecimal(page.threshold);
      rows = append ? [...rows, ...page.images] : page.images;
      total = page.total;
      paintKinds(page.counts_by_kind);
      status.replaceChildren(total === 0 ? el("p", { class: "muted", text: t("ui.evaluate.errors.none") }) : el("p", { class: "muted", text: t("ui.evaluate.errors.total", { count: total, shown: formatNumber(total) }) }));
      body.hidden = total === 0;
      show(append ? at : 0);
    } catch (error) {
      if (ticket !== asked) {
        return;
      }
      body.hidden = true;
      if (error.code === "errors_not_available") {
        filters.hidden = true;
        status.replaceChildren(el("p", { class: "muted", text: t("ui.evaluate.errors.unavailable") }));
        return;
      }
      status.replaceChildren(el("p", { class: "field-error", text: `${t("ui.evaluate.errors.failed")} ${errorText(error)}` }), el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.evaluate.errors.retry"), onclick: () => load(append) }));
    }
  }

  /**
   * Change the filters and read the first page again.
   * @param {Object} changes - the filters that changed.
   */
  function reload(changes) {
    Object.assign(state, changes);
    load(false);
  }

  element.addEventListener("keydown", (event) => {
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement || event.ctrlKey || event.metaKey || event.altKey) {
      return;
    }
    const next = moveWithKey(rows.length, at, event.key);
    if (next !== null) {
      event.preventDefault();
      show(next, true);
      return;
    }
    const kind = KINDS[Number(event.key) - 1];
    if (kind) {
      event.preventDefault();
      toggle(kind);
    } else if (event.key === "h" || event.key === "H") {
      state.hidden = true;
      viewer.classList.add("errors-hide");
    }
  });
  element.addEventListener("keyup", (event) => {
    if (event.key === "h" || event.key === "H") {
      state.hidden = false;
      viewer.classList.remove("errors-hide");
    }
  });
  paintKinds(null);
  body.hidden = true;
  return { element, open: () => load(false) };
}
