/**
 * The measure of a version of polygons and masks in Evaluate: where the reference comes from and its n, the tiles
 * of the primary numbers with their interval written and drawn (mask mAP50 for separate objects, mIoU for the class of each pixel),
 * the table per class, and the worst images first. A worst image opens its viewer; for the class of each pixel the
 * viewer can lay the difference of the predicted regions and the reference over the image: a two-tone hatch (the
 * suggestion colour next to its black companion) where only the model has a region, the same in the reference colour
 * where only the reference has one, and a plain tint where both have a different class. Nothing here changes a label or promotes a version.
 * @module components/evaluate-masks
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber } from "../shell/format.js";
import { icon } from "../shell/icons.js";
import { t } from "../shell/i18n.js";
import { isUnscored, leftOutText, measureStatus, noMeasureText } from "../shell/measure.js";
import { DETECTION } from "../shell/types.js";
import { boxRange, completeWord, referenceLeft } from "./evaluate-boxes.js";
import { classChip, classOf } from "./class-chip.js";
import { glossNote } from "./evaluate-gloss.js";
import { intervalHow } from "./evaluate-measure.js";
import { intervalBar } from "./interval-bar.js";
import { similarNote } from "./version-card.js";

/** The worst images listed at first. */
const PAGE = 12;
/** The codes of the overlay PNG (`agreement_map`): same class, only the model, only the reference, a different class. */
const CODE = { match: 1, extra: 2, missed: 3, wrong: 4 };
/** The words of the legend, in the order of the codes. */
const LEGEND = [["match", "ui.evaluate.mask.legend.match"], ["extra", "ui.evaluate.mask.legend.extra"], ["missed", "ui.evaluate.mask.legend.missed"], ["wrong", "ui.evaluate.mask.legend.wrong"]];
/** The pixels of one period of the two-tone hatch: the coloured line, its companion line, then the gap (as `--hatch-extra`). */
const HATCH = { line: 2, companion: 4, period: 8 };
/** The tiles of each output: the key of the measure and its label. */
const TILES = {
  instance_masks: [["map50", "ui.evaluate.mask.map"], ["map50_95", "ui.evaluate.mask.map_strict"], ["recall", "ui.evaluate.box.recall"], ["precision", "ui.evaluate.box.precision"]],
  region_probs: [["miou", "ui.evaluate.region.miou"], ["dice", "ui.evaluate.region.dice"], ["pixel_accuracy", "ui.evaluate.region.accuracy"]],
};

/**
 * Tell which output a measure is of.
 * @param {Object} measure - the measure of a card.
 * @returns {boolean} true for the class of each pixel (`region_probs`).
 */
export function isRegions(measure) {
  return measure.output === "region_probs";
}

/**
 * Give the pixel of a two-tone hatch: the coloured line, the line of its companion, and the gap.
 * @param {number} along - the position across the stripes (`x + y` or `x - y`).
 * @param {number[]} colour - the RGB of the coloured line.
 * @param {number[]} companion - the RGB of the companion line.
 * @returns {number[]} `[r, g, b, a]`; transparent in the gap.
 */
function hatchPixel(along, colour, companion) {
  const step = ((along % HATCH.period) + HATCH.period) % HATCH.period;
  if (step < HATCH.line) {
    return [...colour, 235];
  }
  return step < HATCH.companion ? [...companion, 235] : [0, 0, 0, 0];
}

/**
 * Give the colour of a pixel of the overlay for a code of the agreement.
 * @param {number} code - 0 to 4 (`CODE`).
 * @param {number} x - the column.
 * @param {number} y - the row.
 * @param {{suggest: number[], reference: number[], companion: number[]}} colours - the RGB of the two colours of the
 * canvas and of the companion line that sits next to each hatch line.
 * @returns {number[]} `[r, g, b, a]`; transparent for no region and for the gaps of a hatch.
 */
export function overlayPixel(code, x, y, colours) {
  if (code === CODE.match) {
    return [...colours.reference, 56];
  }
  if (code === CODE.extra) {
    return hatchPixel(x + y, colours.suggest, colours.companion);
  }
  if (code === CODE.missed) {
    return hatchPixel(x - y, colours.reference, colours.companion);
  }
  if (code === CODE.wrong) {
    return [...colours.suggest, 110];
  }
  return [0, 0, 0, 0];
}

/**
 * Turn the codes of an overlay into the pixels of a canvas.
 * @param {Uint8ClampedArray} codes - the red channel of the PNG of codes, one value per pixel (taken every 4 bytes).
 * @param {number} width - the width in pixels.
 * @param {number} height - the height in pixels.
 * @param {{suggest: number[], reference: number[], companion: number[]}} colours - the RGB of the colours of the canvas.
 * @returns {Uint8ClampedArray} RGBA pixels.
 */
export function overlayPixels(codes, width, height, colours) {
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const at = y * width + x;
      out.set(overlayPixel(codes[at * 4], x, y, colours), at * 4);
    }
  }
  return out;
}

/**
 * Read a colour of the page as RGB.
 * @param {string} name - the custom property (for example `--suggest-on-canvas`).
 * @returns {number[]} `[r, g, b]`.
 */
function colourOf(name) {
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  probe.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#808080";
  probe.fillRect(0, 0, 1, 1);
  return [...probe.getImageData(0, 0, 1, 1).data.slice(0, 3)];
}

/**
 * Draw one tile of a primary number.
 * @param {string} label - the name of the number.
 * @param {{value: number, low: number, high: number}} estimate - the number and its interval.
 * @param {string} note - the n.
 * @param {boolean} main - the primary number.
 * @returns {HTMLElement} the tile.
 */
function tile(label, estimate, note, main) {
  return el("li", { class: `metric box-tile${main ? " box-tile-main" : ""}` }, el("span", { class: "metric-label", text: label }), el("span", { class: "metric-value", text: formatDecimal(estimate.value) }), el("span", { class: "metric-range", text: t("ui.models.measure.interval", { low: formatDecimal(estimate.low), high: formatDecimal(estimate.high) }) }), intervalBar(estimate), el("span", { class: "metric-note muted", text: note }));
}

/**
 * Write the n of the measure.
 * @param {Object} measure - the measure of the card.
 * @returns {string} the images, and the masks of separate objects.
 */
function nText(measure) {
  const images = formatNumber(measure.n?.images ?? 0);
  return isRegions(measure) ? t("ui.models.measure.region_n", { images }) : t("ui.models.measure.mask_n", { images, masks: formatNumber(measure.n?.instances ?? 0) });
}

/**
 * Draw the tiles, or the sentence that says what is missing.
 * @param {Object} measure - the measure of the card.
 * @returns {HTMLElement} the tiles or the notice.
 */
function drawTiles(measure) {
  if (measureStatus(measure) === "not_enough_data") {
    return el("div", { class: "box-short", role: "status" }, el("span", { class: "ring-dashed ring-lg", "aria-hidden": "true" }), el("p", { text: t(isRegions(measure) ? "ui.models.measure.not_enough_regions" : "ui.models.measure.not_enough_masks", { floor: measure.floor }) }));
  }
  const note = nText(measure);
  const keys = TILES[isRegions(measure) ? "region_probs" : "instance_masks"];
  return el("ul", { class: "box-tiles", "aria-label": t("ui.evaluate.box.tiles") }, ...keys.filter(([key]) => measure[key]).map(([key, label], index) => tile(t(label), measure[key], note, index === 0)));
}

/**
 * Pick the words of the table per class: a region version counts images and pixels, a mask version images and masks.
 * @param {boolean} regions - the measure is of regions.
 * @returns {{caption: string, short: string}} the keys of the caption and of the row under the floor.
 */
export function classWords(regions) {
  return regions ? { caption: "ui.evaluate.mask.classes_caption_regions", short: "ui.evaluate.mask.row_short_regions" } : { caption: "ui.evaluate.mask.classes_caption_masks", short: "ui.evaluate.mask.row_short_masks" };
}

/**
 * Draw the table per class.
 * @param {Object} measure - the measure of the card.
 * @param {Array<Object>} classes - the classes of the type.
 * @returns {HTMLElement} the table.
 */
function drawClasses(measure, classes) {
  const regions = isRegions(measure);
  const words = classWords(regions);
  const first = regions ? "iou" : "ap50";
  const second = regions ? "dice" : "recall";
  const rows = (measure.classes ?? []).map((row) => {
    const main = row[first] ? el("td", { class: "num", text: boxRange(row[first]) }) : el("td", { class: "num" }, el("span", { class: "short-cell" }, el("span", { class: "ring-dashed", "aria-hidden": "true" }), el("span", { text: t(words.short, { n: formatNumber(regions ? row.images : row.instances), floor: measure.floor }) })));
    return el("tr", {}, el("td", {}, classChip(classOf(classes, row.class))), el("td", { class: "num", text: formatNumber(row.images) }), el("td", { class: "num", text: formatNumber(regions ? row.pixels : row.instances) }), main, el("td", { class: "num", text: row[second] ? boxRange(row[second]) : "–" }));
  });
  const head = ["ui.evaluate.class", "ui.evaluate.images", regions ? "ui.evaluate.mask.pixels" : "ui.evaluate.mask.masks", regions ? "ui.evaluate.region.iou" : "ui.evaluate.box.ap", regions ? "ui.evaluate.region.dice" : "ui.evaluate.box.recall"];
  return el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t(words.caption) }), el("thead", {}, el("tr", {}, ...head.map((key, index) => el("th", { scope: "col", class: index === 0 ? null : "num", text: t(key) })))), el("tbody", {}, ...rows)));
}

/**
 * Draw the overlay of a loaded picture of codes into a canvas.
 * @param {HTMLCanvasElement} canvas - the canvas over the image.
 * @param {HTMLImageElement} picture - the loaded PNG of codes.
 */
function drawCodes(canvas, picture) {
  const probe = document.createElement("canvas");
  probe.width = picture.naturalWidth;
  probe.height = picture.naturalHeight;
  const context = probe.getContext("2d", { willReadFrequently: true });
  context.drawImage(picture, 0, 0);
  const codes = context.getImageData(0, 0, probe.width, probe.height).data;
  const colours = { suggest: colourOf("--suggest-on-canvas"), reference: colourOf("--reference-on-canvas"), companion: colourOf("--handle-ring") };
  canvas.width = probe.width;
  canvas.height = probe.height;
  canvas.getContext("2d").putImageData(new ImageData(overlayPixels(codes, probe.width, probe.height, colours), probe.width, probe.height), 0, 0);
}

/**
 * Load the overlay of an image into a canvas.
 * @param {HTMLCanvasElement} canvas - the canvas over the image.
 * @param {string} url - the route of the overlay PNG.
 * @returns {Promise<void>} resolves when it is drawn; rejects when the image has no overlay.
 */
function paintOverlay(canvas, url) {
  return new Promise((resolve, reject) => {
    const picture = new Image();
    picture.onload = () => resolve(drawCodes(canvas, picture));
    picture.onerror = () => reject(new Error("no overlay"));
    picture.src = url;
  });
}

/**
 * Draw the viewer of one image of the evaluation: the image and, for regions, the overlay with its switch and legend.
 * @param {Object} options - what to show.
 * @param {string} options.base - the type path of the API.
 * @param {number} options.number - the version.
 * @param {Object} options.view - the view of the image (`image_id`, `iou`, ...).
 * @param {boolean} options.regions - the version gives the class of each pixel.
 * @returns {HTMLElement} the viewer.
 */
function drawViewer({ base, number, view, regions }) {
  const canvas = el("canvas", { class: "mask-overlay", "aria-hidden": "true", hidden: !regions });
  const note = el("p", { class: "muted", role: "status" });
  const toggle = el("input", { type: "checkbox", id: `mask-overlay-${number}`, checked: true });
  toggle.addEventListener("change", () => {
    canvas.hidden = !toggle.checked;
  });
  const legend = el("ul", { class: "mask-legend", "aria-label": t("ui.evaluate.mask.legend.title") }, ...LEGEND.map(([key, label]) => el("li", { class: `mask-legend-item mask-legend-${key}` }, el("span", { class: "mask-swatch", "aria-hidden": "true" }), el("span", { text: t(label) }))));
  const stage = el("div", { class: "mask-stage" }, el("img", { src: `/api/images/${view.image_id}/view`, alt: "", decoding: "async" }), canvas);
  if (regions) {
    paintOverlay(canvas, `${base}/models/${number}/measure/images/${view.image_id}/overlay`).catch(() => {
      canvas.hidden = true;
      toggle.disabled = true;
      note.textContent = errorText({ code: "no_measure_overlay", params: {} });
    });
  }
  const iou = view.iou === null || view.iou === undefined ? "–" : formatDecimal(view.iou);
  return el("div", { class: "errors-viewer mask-viewer" }, el("p", { class: "muted", text: t("ui.evaluate.mask.iou_of", { value: iou }) }), stage, regions ? el("div", { class: "field-inline" }, toggle, el("label", { for: toggle.id, text: t("ui.evaluate.mask.show_overlay") })) : null, regions ? legend : null, note);
}

/**
 * Make one thumbnail of the worst images: picking it marks it and shows its viewer.
 * @param {{base: string, number: number, regions: boolean, viewer: HTMLElement}} ctx - the version and the host of the viewer.
 * @param {Object} view - the view of the image (`image_id`, `iou`, ...).
 * @param {HTMLElement[]} buttons - the thumbnails of the row (filled while they are made).
 * @returns {HTMLElement} the button.
 */
function worstThumb({ base, number, regions, viewer }, view, buttons) {
  const button = el("button", { type: "button", class: "errors-thumb", onclick: () => pickThumb(buttons, button, viewer, { base, number, view, regions }) }, el("img", { src: `/api/images/${view.image_id}/thumb`, alt: "", loading: "lazy", decoding: "async" }), el("span", { class: "errors-thumb-counts", text: t("ui.evaluate.mask.iou_of", { value: view.iou === null ? "–" : formatDecimal(view.iou) }) }));
  return button;
}

/**
 * Mark the thumbnail picked and show the viewer of its image.
 * @param {HTMLElement[]} buttons - the thumbnails of the row.
 * @param {HTMLElement} button - the one picked.
 * @param {HTMLElement} viewer - where the viewer goes.
 * @param {Object} options - what `drawViewer` takes.
 */
function pickThumb(buttons, button, viewer, options) {
  buttons.forEach((other) => other.removeAttribute("aria-current"));
  button.setAttribute("aria-current", "true");
  viewer.replaceChildren(drawViewer(options));
}

/**
 * Fill the row of the worst images with the page that arrived.
 * @param {{base: string, number: number, regions: boolean, viewer: HTMLElement}} ctx - the version and the host of the viewer.
 * @param {HTMLElement} list - the row.
 * @param {HTMLElement} section - the section (it shows a sentence when there are none).
 * @param {{images: Object[]}} page - the worst images.
 */
function fillWorst(ctx, list, section, page) {
  const buttons = [];
  page.images.forEach((view) => buttons.push(worstThumb(ctx, view, buttons)));
  list.replaceChildren(...buttons.map((button) => el("li", {}, button)));
  if (buttons.length === 0) {
    section.replaceChildren(el("p", { class: "muted", text: t("ui.evaluate.mask.no_images") }));
  }
}

/**
 * Draw the worst images: a row of thumbnails with their IoU, and the viewer of the one picked.
 * @param {Object} options - what to show.
 * @param {string} options.base - the type path of the API.
 * @param {number} options.number - the version.
 * @param {boolean} options.regions - the version gives the class of each pixel.
 * @returns {HTMLElement} the section (it fills in when the images arrive).
 */
function drawWorst({ base, number, regions }) {
  const list = el("ul", { class: "mask-worst", "aria-label": t("ui.evaluate.mask.worst") });
  const viewer = el("div", { class: "mask-viewer-host" });
  const section = el("section", { class: "mask-worst-section", "aria-labelledby": `mask-worst-${number}` }, el("h3", { id: `mask-worst-${number}`, text: t("ui.evaluate.mask.worst") }), el("p", { class: "muted", text: t("ui.evaluate.mask.worst_help") }), list, viewer);
  const ctx = { base, number, regions, viewer };
  api(`${base}/models/${number}/measure/images?limit=${PAGE}`, { quiet: true }).then((page) => fillWorst(ctx, list, section, page)).catch((error) => {
    section.replaceChildren(el("p", { class: "muted", text: errorText(error) }));
  });
  return section;
}

/**
 * Draw the chips only the measure of separate objects has: whether the reference lists every object, and the warning
 * of a small sample.
 * @param {Object} measure - the measure of the card.
 * @returns {Array<HTMLElement>} the chips (none for the class of each pixel).
 */
function instanceChips(measure) {
  if (isRegions(measure)) {
    return [];
  }
  const complete = el("span", { class: "badge", text: t(`ui.evaluate.box.complete.${completeWord(measure.complete)}`) });
  if (!measure.small_sample) {
    return [complete];
  }
  const tip = t("ui.evaluate.mask.few_tip");
  return [complete, el("span", { class: "badge badge-warn", title: tip, tabindex: "0" }, icon("warning"), el("span", { text: t("ui.evaluate.mask.few") }), el("span", { class: "sr-only", text: tip }))];
}

/**
 * Say what the range is, and that a reference that may not list every object can make the number read low.
 * @param {Object} measure - the measure of the card.
 * @returns {string} the text.
 */
function rangeHelp(measure) {
  const range = t("ui.evaluate.box.range_help");
  return isRegions(measure) || completeWord(measure.complete) === "all" ? range : `${range} ${t("ui.evaluate.mask.incomplete")}`;
}

/**
 * Draw the measure of a version of polygons and masks.
 * @param {Object} card - the version card.
 * @param {Array<Object>} classes - the classes of the type.
 * @param {{base: string, dataHref: string, reference: number|null, onMeasure: Function|null, leaveOut: boolean}} options - the
 *   type path of the API, where images are kept to measure, the reference images now, what "Measure again" does (null:
 *   no button) and the saved choice to leave difficult objects out (a measure made with the other choice says so).
 * @returns {HTMLElement} the measure, or the honest sentence when there is none.
 */
export function drawMaskMeasure(card, classes, { base, dataHref, reference = null, onMeasure = null, leaveOut = false }) {
  const measure = card.measure ?? { status: "none" };
  if (isUnscored(measure)) {
    return el("div", { class: "eval-measure" }, el("p", { class: "muted", text: t("ui.evaluate.mask.unscored", { images: formatNumber(measure.n.images) }) }));
  }
  if (measureStatus(measure) === "none") {
    return el("div", { class: "eval-measure" }, el("p", { class: "muted", text: noMeasureText(measure, "ui.models.boxrun.no_reference") }), el("a", { class: "btn btn-secondary btn-sm", href: dataHref, text: t("ui.models.boxrun.reserve") }));
  }
  const subset = measure.subset ?? { total: measure.n.images, used: measure.n.images };
  const source = t(subset.used < subset.total ? "ui.evaluate.mask.source_sample" : "ui.evaluate.mask.source", { total: formatNumber(subset.total), used: formatNumber(subset.used) });
  const chips = el("div", { class: "box-chips" }, el("span", { class: "badge", text: source }), el("span", { class: "badge", text: t(isRegions(measure) ? "ui.models.output.region_probs" : "ui.models.output.instance_masks") }), measure.left_out > 0 ? el("span", { class: "badge", text: leftOutText(measure, "ui.evaluate.left_out_shapes") }) : null, measure.without_answer > 0 ? el("span", { class: "badge badge-warn", text: t("ui.evaluate.mask.without_answer", { count: measure.without_answer }) }) : null, ...instanceChips(measure));
  // a version made from the boxes of a detection version gets no mask where that version gave no boxes
  const derived = card.source?.type === DETECTION && measure.without_answer > 0 ? el("p", { class: "muted", text: t("ui.evaluate.mask.without_answer_derived", { count: measure.without_answer, n: formatNumber(measure.without_answer), model: card.source.version }) }) : null;
  const fewTip = measure.small_sample && !isRegions(measure) ? el("p", { text: t("ui.evaluate.mask.few_tip") }) : null;
  const help = el("div", { class: "box-caption" }, el("p", { text: rangeHelp(measure) }), el("details", {}, el("summary", { text: t("ui.evaluate.box.more") }), intervalHow(measure), fewTip));
  const left = referenceLeft(measure, reference);
  const changed = left ? el("div", { class: "notice notice-info", role: "status" }, el("p", { text: t("ui.evaluate.box.changed", { n: formatNumber(left.made), m: formatNumber(left.left) }) }), el("span", { class: "badge", text: t("ui.evaluate.box.as_measured") }), onMeasure ? el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.evaluate.box.measure_again"), onclick: onMeasure }) : null) : null;
  const stale = (measure.leave_out_difficult ?? false) === leaveOut ? null : el("div", { class: "notice notice-info", role: "status" }, el("p", { text: t(leaveOut ? "ui.evaluate.options.stale_on_shapes" : "ui.evaluate.options.stale_off_shapes") }), onMeasure ? el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.evaluate.box.measure_again"), onclick: onMeasure }) : null);
  return el("div", { class: "eval-measure" }, chips, derived, changed, stale, help, similarNote(measure), drawTiles(measure), glossNote(isRegions(measure) ? "ui.evaluate.region.gloss" : "ui.evaluate.mask.gloss"), el("div", { class: "box-classes-table" }, el("h3", { text: t("ui.evaluate.box.classes_title") }), drawClasses(measure, classes)), drawWorst({ base, number: card.number, regions: isRegions(measure) }));
}
