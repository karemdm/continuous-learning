/**
 * The card of one version: what it is (family, size, device, when), what it learned from, what it measured on the
 * reference images with its intervals and n, how its training went (for a fine-tuned one) and what a person can do
 * with it: make it current, run it again on the images nobody labeled, export it, compare it. A number never shows
 * without its n, and a version that was not measured says why.
 * @module components/version-card
 */

import { headName } from "./learn-texts.js";
import { el } from "../shell/dom.js";
import { FINETUNE, findVariant, localized, nameWithSize } from "../shell/families.js";
import { formatDecimal, formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { sectionHref } from "../shell/current-project.js";
import { icon } from "../shell/icons.js";
import { allLeftOut, anomalyLevelNotes, changedSinceText, levelCounts, measureStatus, noMeasureText, rangeText, similarText } from "../shell/measure.js";
import { ANOMALY, BOX_TYPES, CLASSIFICATION, SHAPE_TYPES } from "../shell/types.js";
import { multiTiles, plainScore } from "./evaluate-multi.js";
import { IDS_KEY, IDS_MAX } from "./ids-chip.js";
import { noLikelyText } from "./boxes/box-threshold.js";
import { examplesList } from "./example-chips.js";
import { usedText } from "./likely-choice.js";
import { reserveLink } from "./reserve-link.js";
import { noLikelyMaskText } from "./shapes/mask-threshold.js";
import { drawCurves, metricOf } from "./run-chart.js";
import { paramRows, splitNote, tile, warningNotes } from "./run-detail.js";

/**
 * Say how the suggestions of a version split by level (`levelCounts`, as Runs and Evaluate count them).
 * @param {Object} suggested - the `suggested` of a card (`likely`, `uncertain`, and `boxes` or `n` for the total).
 * @returns {string} for example "Likely: 4 · Uncertain: 10" for boxes, or with Don't know when some are left and always
 *   for a type of the whole image ("Likely: 21 · Uncertain: 9 · Don't know: 0").
 */
export function suggestedLevels(suggested) {
  const counts = levelCounts(suggested);
  const values = { likely: formatNumber(counts.likely), uncertain: formatNumber(counts.uncertain), rest: formatNumber(counts.dontKnow) };
  // a type of the whole image always names Don't know, as the review chips of Label do, so the counts add up
  const wholeImage = suggested.boxes === undefined && suggested.masks === undefined;
  return t(counts.dontKnow > 0 || wholeImage ? "ui.models.card.suggested_rest" : "ui.models.card.suggested", values);
}

/**
 * Give the family and size of a card as one name.
 * @param {Object} card - a version card.
 * @param {Array<Object>} families - the family catalogue.
 * @returns {string} for example "Fine-tuning (timm) · EfficientNet-B0".
 */
export function versionName(card, families) {
  const family = families.find((item) => item.id === card.family);
  const variant = card.variant ?? card.extractor?.variant ?? "";
  // a memory family whose variants name a backbone (cls-memory-timm) records the variant of that backbone
  const backbone = card.extractor ? `${card.extractor.component}:${card.extractor.variant}` : null;
  const found = family?.variants.find((item) => item.component_variant === backbone) ?? findVariant(family, variant);
  return nameWithSize(localized(family?.name) || card.family, found?.label ?? variant);
}

/**
 * Tell whether a card is a fine-tuned version (it keeps weights and can predict and export).
 * @param {Object} card - a version card.
 * @returns {boolean} true for a fine-tuned one.
 */
export function isFinetuned(card) {
  return card.approach === FINETUNE;
}

/**
 * Tell whether a card is a version of a type of boxes (its measure is mAP50 on reference boxes).
 * @param {Object} card - a version card.
 * @returns {boolean} true for a detection version.
 */
function isBoxCard(card) {
  return BOX_TYPES.has(card.type);
}

/**
 * Tell whether a card is a version of polygons and masks (its measure is mask mAP50 or mIoU, by its output).
 * @param {Object} card - a version card.
 * @returns {boolean} true for a segmentation version.
 */
export function isShapeCard(card) {
  return SHAPE_TYPES.has(card.type);
}

/** The tiles of the measure of a segmentation version, by the output of the model: the key of the measure and its label. */
const SHAPE_TILES = {
  instance_masks: [["map50", "ui.evaluate.mask.map"], ["map50_95", "ui.evaluate.mask.map_strict"], ["recall", "ui.evaluate.box.recall"], ["precision", "ui.evaluate.box.precision"]],
  region_probs: [["miou", "ui.evaluate.region.miou"], ["dice", "ui.evaluate.region.dice"], ["pixel_accuracy", "ui.evaluate.region.accuracy"]],
};

/**
 * Write the n of a measure of a segmentation version: its images and, for separate objects, its masks.
 * @param {Object} measure - the measure of the card (`n`, `output`).
 * @returns {string} for example "12 images, 24 masks" or "12 images".
 */
function shapeN(measure) {
  const images = formatNumber(measure.n?.images ?? 0);
  return measure.output === "region_probs" ? t("ui.models.measure.region_n", { images }) : t("ui.models.measure.mask_n", { images, masks: formatNumber(measure.n?.instances ?? 0) });
}

/**
 * Make the tiles of a segmentation version: mask mAP50 and mAP50-95 with recall and precision for separate objects, mIoU with
 * Dice and pixel accuracy for the class of each pixel, each with its interval and n.
 * @param {Object} measure - the measure of the card.
 * @returns {HTMLElement} the tiles, or the sentence that says why there is no measure.
 */
function shapeMeasureTiles(measure) {
  const status = measureStatus(measure);
  if (status === "none") {
    return el("p", { class: "muted" }, noMeasureText(measure, "ui.models.measure.none"), " ", reserveLink());
  }
  if (status === "not_enough_data") {
    return el("p", { class: "notice-inline", text: t(measure.output === "region_probs" ? "ui.models.measure.not_enough_regions" : "ui.models.measure.not_enough_masks", { floor: measure.floor }) });
  }
  const n = shapeN(measure);
  const part = (label, key) => (measure[key] ? el("div", { class: "metric" }, el("span", { class: "metric-label", text: label }), el("span", { class: "metric-value", text: formatDecimal(measure[key].value) }), el("span", { class: "metric-range", text: t("ui.models.measure.interval", { low: formatDecimal(measure[key].low), high: formatDecimal(measure[key].high) }) }), el("span", { class: "metric-note muted", text: n })) : null);
  return el("div", { class: "metrics" }, ...(SHAPE_TILES[measure.output] ?? SHAPE_TILES.instance_masks).map(([key, label]) => part(t(label), key)));
}

/**
 * Write the n of a measure of boxes: its images and its boxes.
 * @param {{images: number, instances: number}|undefined} n - the n of the measure.
 * @returns {string} for example "1,214 images, 3,880 boxes".
 */
function boxN(n) {
  return t("ui.models.measure.box_n", { images: formatNumber(n?.images ?? 0), boxes: formatNumber(n?.instances ?? 0) });
}

/**
 * Make the tiles of a version of boxes: mAP50, mAP50-95, recall and precision, each with its interval and n.
 * @param {Object} measure - the measure of the card.
 * @returns {HTMLElement} the tiles, or the sentence that says why there is no measure.
 */
function boxMeasureTiles(measure) {
  const status = measureStatus(measure);
  if (status === "none") {
    return el("p", { class: "muted" }, noMeasureText(measure, "ui.models.measure.none"), " ", reserveLink());
  }
  if (status === "not_enough_data") {
    return el("p", { class: "notice-inline", text: t("ui.models.measure.not_enough_boxes", { n: boxN(measure.n), floor: measure.floor }) });
  }
  const n = boxN(measure.n);
  const part = (label, key) => el("div", { class: "metric" }, el("span", { class: "metric-label", text: label }), el("span", { class: "metric-value", text: formatDecimal(measure[key].value) }), el("span", { class: "metric-range", text: t("ui.models.measure.interval", { low: formatDecimal(measure[key].low), high: formatDecimal(measure[key].high) }) }), el("span", { class: "metric-note muted", text: n }));
  return el("div", { class: "metrics" }, part(t("ui.evaluate.box.map"), "map50"), part(t("ui.evaluate.box.map_strict"), "map50_95"), part(t("ui.evaluate.box.recall"), "recall"), part(t("ui.evaluate.box.precision"), "precision"));
}

/**
 * Add, under the tiles of a measured version of regions, the mIoU of the trivial baseline of its card.
 * @param {HTMLElement} tiles - the tiles of the measure.
 * @param {Object} card - a version card (`measure`, `baseline`).
 * @returns {HTMLElement} the tiles, followed by the sentence of the baseline when the card has one.
 */
function withBaseline(tiles, card) {
  const prior = card.baseline?.miou;
  if (!prior || measureStatus(card.measure ?? { status: "none" }) !== "measured") {
    return tiles;
  }
  return el("div", {}, tiles, el("p", { class: "muted", text: t("ui.models.measure.baseline_regions", { value: formatDecimal(prior.value) }) }));
}

/**
 * Make the tiles that say what the version measured on the reference images.
 * @param {Object} card - a version card.
 * @returns {HTMLElement} the tiles, or the sentence that says why there is no measure.
 */
export function measureTiles(card) {
  if (isShapeCard(card)) {
    return withBaseline(shapeMeasureTiles(card.measure ?? { status: "none" }), card);
  }
  if (isBoxCard(card)) {
    return boxMeasureTiles(card.measure ?? { status: "none" });
  }
  const measure = card.measure ?? { status: "none", n: 0 };
  const status = measureStatus(measure);
  if (status === "none") {
    return el("p", { class: "muted" }, noMeasureText(measure, "ui.models.measure.none"), " ", reserveLink());
  }
  if (status === "not_enough_data") {
    return el("p", { class: "notice-inline", text: t("ui.models.measure.not_enough", { n: formatNumber(measure.n), floor: measure.floor }) });
  }
  if (measure.multi_label) {
    return el("div", {}, el("div", { class: "metrics" }, ...multiTiles(measure)), el("p", { class: "muted", text: t("ui.evaluate.multi.gloss") }));
  }
  const n = t("ui.models.measure.images_n", { n: formatNumber(measure.n) });
  const part = (label, key) => el("div", { class: "metric" }, el("span", { class: "metric-label", text: label }), el("span", { class: "metric-value", text: formatDecimal(measure[key].value) }), el("span", { class: "metric-range", text: t("ui.models.measure.interval", { low: formatDecimal(measure[key].low), high: formatDecimal(measure[key].high) }) }), el("span", { class: "metric-note muted", text: n }));
  if (measure.auroc) {
    const shares = measure.at_threshold;
    return el(
      "div",
      {},
      el("div", { class: "metrics" }, part(t("ui.models.compare.auroc"), "auroc")),
      shares
        ? el("p", { class: "muted anomaly-shares", text: t(shares.counted === "cross_fitted" ? "ui.models.card.anomaly_at_threshold_cross_fitted" : "ui.models.card.anomaly_at_threshold", {
          found: formatNumber(shares.defects_found.hits), defects: formatNumber(shares.defects_found.n),
          flagged: formatNumber(shares.normal_flagged.hits), normal: formatNumber(shares.normal_flagged.n),
        }) })
        : null,
    );
  }
  return el("div", {}, el("div", { class: "metrics" }, part(t("ui.evaluate.macro"), "macro_f1"), part(t("ui.evaluate.accuracy"), "accuracy"), part(t("ui.evaluate.balanced"), "balanced_accuracy")), el("p", { class: "muted", text: t("ui.evaluate.gloss.metrics") }));
}

/**
 * Make the line that says how many images kept to measure the measure left out as nearly the same as an example.
 * @param {Object|undefined} measure - the measure of a card (`similar_to_example`).
 * @returns {HTMLElement|null} the line, or null when none was left out (or all were: the sentence of no measure says it).
 */
export function similarNote(measure) {
  const text = allLeftOut(measure) ? "" : similarText(measure);
  return text ? el("p", { class: "muted similar-note", text }) : null;
}

/**
 * Make the line that says the measure counts images that changed role or were excluded since it was measured.
 * @param {Object} card - the version card (`measure_not_comparable`).
 * @returns {HTMLElement|null} the line, or null when the measure still grades the images kept to measure of now.
 */
function changedNote(card) {
  const text = changedSinceText(card);
  return text ? el("p", { class: "muted", text }) : null;
}

/**
 * Say, under "Suggestions made", that the suggestions on the images no longer come from this version.
 * @param {Object} card - the card of the version.
 * @param {number|null|undefined} suggesting - the version the suggestions on the images come from, null for none,
 *   undefined when not known.
 * @returns {string} the note, or "" when the version made none or its suggestions are the ones on the images.
 */
function shownNote(card, suggesting) {
  if (!card.suggested?.n || suggesting === undefined || suggesting === card.number) {
    return "";
  }
  return suggesting === null ? t("ui.models.card.suggestions_none") : t("ui.models.card.suggestions_replaced", { model: suggesting });
}

/**
 * Make the "Suggestions made" tile: the images with suggestions, as the labels summary counts them. A version that
 * finds objects adds how many boxes or regions those images hold, with their levels, as a second labelled number.
 * @param {Object} card - the card of the version.
 * @param {number|null|undefined} suggesting - the version the suggestions on the images come from.
 * @returns {HTMLElement} the tile.
 */
function suggestionsTile(card, suggesting) {
  const made = card.suggested;
  const objects = made?.boxes ?? made?.masks;
  const images = made?.n ?? 0;
  const count = objects === undefined ? "" : t(made.boxes === undefined ? "ui.models.card.suggested_regions" : "ui.models.card.suggested_boxes", { count: formatNumber(objects), images: formatNumber(images) });
  const note = [count, images > 0 ? suggestedLevels(made) : "", made ? t("ui.models.card.suggestions_help") : "", shownNote(card, suggesting)];
  return tile(t(objects === undefined ? "ui.models.card.suggestions" : "ui.models.card.suggestions_images"), formatNumber(images), note.filter(Boolean).join(" · "));
}

/**
 * Say which Likely level a version used: the one of the target chosen on an earlier version, or its own (with the
 * reason when a target could not be used). A fine-tune counts its validation examples, the ones it sets the level on.
 * @param {Object} card - the version card.
 * @returns {HTMLElement|null} the line, or null for a card made before the level was kept. A version of boxes or masks
 *   that cannot call a suggestion Likely says why.
 */
export function likelyUsedNote(card) {
  const calibration = card.levels?.likely;
  if ((BOX_TYPES.has(card.type) || SHAPE_TYPES.has(card.type)) && calibration && calibration.status !== "calibrated") {
    // the images left are those of the time of the card: the review bar, which reads them now, says when they fall short
    const { images_left: _left, ...found } = calibration;
    return el("p", { class: "muted likely-used", text: `${(BOX_TYPES.has(card.type) ? noLikelyText : noLikelyMaskText)(found)} ${t("ui.likely.what")}` });
  }
  const checking = card.approach === "finetune" && typeof card.split?.validation === "number";  // a fine-tune sets it on its validation examples
  const own = card.head?.likely ? { ...card.head.likely, examples: checking ? card.split.validation : card.support?.n ?? 0, checking } : null;
  const text = usedText(card.number, card.likely_level, card.type, own);
  return text ? el("p", { class: "muted likely-used", text: `${text} ${t("ui.likely.what")}` }) : null;
}

/**
 * Tell whether a version can answer the images nobody labeled: a fine-tuned version, one of shapes, one of examples
 * with a head and one of anomaly with a bank.
 * @param {Object} card - the version card.
 * @returns {boolean} true when the version can suggest labels for new images.
 */
export function answersImages(card) {
  return isFinetuned(card) || isShapeCard(card) || (card.type === CLASSIFICATION && card.artefact?.kind === "head") || (card.type === ANOMALY && card.artefact?.kind === "bank");
}

/**
 * Draw the card of a version.
 * @param {Object} card - the card (`GET .../models/{n}`).
 * @param {Object} options - how to draw it.
 * @param {Array<Object>} options.families - the family catalogue.
 * @param {Array<Object>} options.classes - the classes of the type.
 * @param {boolean} options.isCurrent - this version is the current one. The version in use (the current one, or the one
 *   the suggestions come from) says when the labels changed since it learned (`data_changed` of the list).
 * @param {boolean} [options.pinned=true] - the current version was pinned; while none is, the newest is the current one and
 *   its card offers to pin it instead of making it current.
 * @param {boolean} options.canCompare - there are two or more versions, so one can be compared with another.
 * @param {{open: boolean}} options.view - whether the table of the epochs is shown.
 * @param {Object} options.actions - `{makeCurrent, predict, export, exportData, compare, remove}` handlers
 *   (`exportData` exports the images it learned from and
 *   was measured on, offered when the version kept their ids).
 * @param {{text: string, busy: boolean}|null} options.predicting - the state of a prediction that runs.
 * @param {{accepted: number, reviewed: number, fraction: number}|null} [options.review] - what a person did with the
 *   suggestions of this round: how many were accepted without edit (a line under what the version learned).
 * @param {number|null} [options.suggesting] - the version the suggestions on the images come from (`suggesting` of
 *   the list), or null when they come from none; when it is another version, the tile of the suggestions says so.
 * @returns {HTMLElement} the card.
 */
export function drawVersionCard(card, { families, classes, isCurrent, pinned = true, canCompare, view, actions, predicting, review = null, suggesting }) {
  const finetuned = isFinetuned(card);
  const family = families.find((item) => item.id === card.family);
  const title = `m${card.number} · ${versionName(card, families)}`;
  const buttons = [];
  if (!isCurrent || !pinned) {
    const label = isCurrent ? "ui.models.versions.pin_current" : "ui.models.versions.make_current";
    const help = isCurrent ? t("ui.models.versions.pin_current_help", { model: card.number }) : null;  // pinning a current one changes nothing in sight
    buttons.push(el("button", { type: "button", class: `btn ${isCurrent ? "btn-secondary" : "btn-primary"}`, title: help, onclick: () => actions.makeCurrent(card.number) }, icon("check"), el("span", { text: t(label) })));
  }
  const shapes = isShapeCard(card);
  const filesMissing = card.model_files_missing === true;  // imported without the files of its model: nothing that loads it
  if (isCurrent && answersImages(card) && !filesMissing) {
    buttons.push(el("button", { type: "button", class: "btn btn-secondary", disabled: predicting?.busy === true, onclick: () => actions.predict(card.number) }, icon("sparkle"), el("span", { text: t("ui.models.predict.button") })));
  }
  if (card.exportable === true) {  // the server decides which versions export to ONNX
    buttons.push(el("button", { type: "button", class: "btn btn-secondary", title: t("ui.models.export.what"), onclick: () => actions.export(card.number) }, icon("download"), el("span", { text: t("ui.models.export.button") })));
  }
  // a version whose files are missing keeps Export in view, disabled, with the reason also written under the head;
  // a kind of version that never exports has no button at all
  if (card.exportable === false && filesMissing) {
    const exportReason = `export-reason-${card.number}`;
    const why = t("ui.models.versions.files_missing_help");
    buttons.push(el("button", { type: "button", class: "btn btn-secondary", disabled: true, title: why, "aria-describedby": exportReason }, icon("download"), el("span", { text: t("ui.models.export.button") })));
    buttons.push(el("span", { id: exportReason, class: "sr-only", text: why }));
  }
  if (canCompare) {  // a single version has nothing to compare with: no button that can never be used
    buttons.push(el("button", { type: "button", class: "btn btn-secondary", onclick: () => actions.compare(card.number) }, icon("compare"), el("span", { text: t("ui.models.compare.with") })));
  }
  // the only place a version is deleted: a visible button, not a menu of one item
  buttons.push(el("button", { type: "button", class: "btn btn-secondary btn-danger-outline", "aria-label": t("ui.models.versions.delete_named", { model: card.number }), onclick: () => actions.remove(card.number) }, icon("trash"), el("span", { text: t("ui.models.delete.button") })));
  const head = el("div", { class: "run-head" }, el("div", { class: "run-title" }, el("h2", { text: title }), isCurrent ? el("span", { class: "badge badge-brand" }, icon("check"), el("span", { text: t("ui.models.versions.current") })) : null, (isCurrent || suggesting === card.number) && card.data_changed === true ? el("span", { class: "badge badge-warn", title: t("ui.models.versions.data_changed_help"), text: t("ui.models.versions.data_changed") }) : null, shapes && card.output ? el("span", { class: "badge", text: t(card.output === "region_probs" ? "ui.models.output.region_probs" : "ui.models.output.instance_masks") }) : null, card.source_stale ? el("span", { class: "badge badge-warn", title: t("ui.models.versions.stale_help"), text: t("ui.models.versions.stale") }) : null, card.stale ? el("span", { class: "badge badge-warn", title: t("ui.models.versions.stale_regions_help"), text: t("ui.models.versions.stale_regions") }) : null, card.needs_reinstall ? el("span", { class: "badge badge-warn", title: t("ui.models.versions.needs_reinstall_help"), text: t("ui.models.versions.needs_reinstall") }) : null, filesMissing ? el("span", { class: "badge badge-warn", text: t("ui.models.versions.files_missing") }) : null), el("div", { class: "card-actions" }, ...buttons));
  const note = card.source && card.approach === "derived" && !shapes ? el("p", { class: "muted version-source", text: [t(card.source.type === ANOMALY ? "ui.models.versions.follows_anomaly" : "ui.models.versions.follows", { model: card.source.model }), isCurrent ? t("ui.models.predict.derived") : ""].filter(Boolean).join(" ") }) : isCurrent && !answersImages(card) ? el("p", { class: "muted", text: t("ui.models.predict.memory") }) : card.output === "region_probs" && card.provides_scores === false ? el("p", { class: "muted", text: t("ui.models.output.no_scores") }) : null;
  const status = predicting ? el("p", { class: "muted", role: "status", text: predicting.text }) : null;
  const missing = filesMissing ? el("p", { class: "muted version-files-missing", text: t("ui.models.versions.files_missing_help") }) : null;
  const boxes = isBoxCard(card) || shapes;
  const examplesNote = shapes ? t("ui.models.card.object_note", { objects: formatNumber(card.counts?.instances ?? 0) }) : boxes ? t("ui.models.card.box_note", { boxes: formatNumber(card.counts?.instances ?? 0) }) : "";
  const accepted = review && review.reviewed > 0
    ? el("p", { class: "muted version-accepted", "data-round": String(card.number), text: t("ui.models.card.accepted", { round: card.number, accepted: formatNumber(review.accepted), reviewed: formatNumber(review.reviewed), share: formatPercent(review.fraction) }) })
    : null;
  const rejections = card.rejections > 0 ? el("p", { class: "muted version-rejections", text: t("ui.models.card.rejections", { count: card.rejections }) }) : null;
  const learned = el("div", { class: "metrics" }, tile(t(boxes ? "ui.models.card.images" : "ui.models.card.examples"), formatNumber(card.support?.n ?? 0), [examplesNote, finetuned && card.split ? t("ui.models.run.split", { train: card.split.train, validation: card.split.validation }) : "", card.support_missing > 0 ? t("ui.models.card.examples_missing", { count: card.support_missing }) : "", card.support_missing === null ? t("ui.models.card.examples_unknown") : ""].filter(Boolean).join(" · ")), finetuned && card.validation ? checkingTile(card) : null, !finetuned && typeof card.head?.loo_accuracy === "number" ? tile(t("ui.models.card.own_examples"), formatPercent(card.head.loo_accuracy), t("ui.models.versions.val_loo_help")) : null, suggestionsTile(card, suggesting));
  const perClass = el("div", { class: "side-block" }, el("h3", { class: "side-label", text: t(shapes ? "ui.models.train.objects" : boxes ? "ui.models.train.boxes" : "ui.models.train.examples") }), examplesList(classes, card.support?.per_class ?? {}));
  // the date is in the Created column of the row above, so the facts hold only the head of a memory
  const facts = !finetuned && card.head?.head ? el("dl", { class: "facts" }, el("dt", { text: t("ui.models.card.head") }), el("dd", { text: headName(card) })) : null;
  const dataLink = card.support_missing !== null && actions.exportData ? el("button", { type: "button", class: "btn btn-link version-data-link", onclick: () => actions.exportData(card.number) }, icon("download"), el("span", { text: t("ui.versiondata.link") })) : null;
  const params = finetuned && Object.keys(card.params ?? {}).length > 0 ? el("details", { class: "run-params" }, el("summary", { text: t("ui.models.run.params") }), el("dl", { class: "facts" }, ...paramRows(card, family).flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: value })]))) : null;
  const curves = finetuned && (card.history?.length ?? 0) > 0 ? drawCurves({ history: card.history, epochs: card.history.length, type: card.type }, card.best_epoch ?? null, view) : null;
  return el("section", { class: "run-card", "aria-label": title }, head, missing, note, status, el("h3", { class: "side-label", text: t("ui.models.card.measure") }), measureTiles(card), similarNote(card.measure), changedNote(card), ...(isAnomalyCard(card) ? anomalyLevelNotes(card.levels).map((text) => el("p", { class: "muted anomaly-note", text })) : []), likelyUsedNote(card), normalAboveLink(card), el("h3", { class: "side-label", text: t("ui.models.card.learned") }), learned, ...(finetuned ? splitNote(card.split) : []), accepted, rejections, ...warningNotes(card.warned), perClass, curves, facts, dataLink, params);
}

/**
 * Make the tile of the best checking score of a fine-tune, in the measure its epochs record (macro-F1, mIoU, mask
 * AP50 or box mAP50).
 * @param {Object} card - a version card of a fine-tune, with `validation`.
 * @returns {HTMLElement} the tile.
 */
export function checkingTile(card) {
  const metric = metricOf(card.history, card.type);
  const macro = metric.key === "val_macro_f1";
  const facts = { n: formatNumber(card.validation.n), epoch: card.best_epoch ?? "–" };
  const note = t(macro ? "ui.models.card.validation_note" : "ui.models.card.validation_note_epoch", facts);
  return tile(t(metric.title), formatDecimal(card.validation[metric.key.replace(/^val_/, "")]), note, macro ? t("ui.models.macro_help") : "");
}

/**
 * Make the link of an anomaly version to the Normal images that score above the threshold of their own bank: it
 * opens Data with those images as the filter. Shown only when there are some.
 * @param {Object} card - a version card.
 * @returns {HTMLAnchorElement|null} the link, or null when the card is not of the anomaly type or lists none.
 */
export function normalAboveLink(card) {
  const ids = (card.normal_above_threshold ?? []).slice(0, IDS_MAX);
  if (!isAnomalyCard(card) || ids.length === 0) {
    return null;
  }
  return el("a", {
    class: "btn-link normal-above-link",
    href: sectionHref("data", null, null, { [IDS_KEY]: ids.join(",") }),
    text: t("ui.models.card.normal_above", { count: ids.length }),
  });
}

/**
 * Tell whether a card is a version of the anomaly type (its measure is the image AUROC).
 * @param {Object} card - a version card.
 * @returns {boolean} true for an anomaly version.
 */
export function isAnomalyCard(card) {
  return card.type === ANOMALY;
}

/**
 * Write the reference macro-F1 of a version for a table cell (mAP50 for a version of boxes, the image AUROC
 * for an anomaly version).
 * @param {Object} card - a version card.
 * @param {boolean} [named=true] - name the metric; false in a column whose header names it already (masks and
 *   regions keep the name: their column names both metrics).
 * @param {boolean} [short=false] - a short line for the table: an anomaly version without enough images to measure
 *   says the counts and the floor without the sentence around them (the sentence goes in the tooltip).
 * @returns {string} the value with its interval and n (images), "Not enough data (n)", "Learned from the images kept to
 *   measure (n)" or "No reference".
 */
export function referenceCell(card, named = true, short = false) {
  const measure = card.measure ?? { status: "none" };
  const status = measureStatus(measure);
  const shapes = isShapeCard(card);
  const boxes = isBoxCard(card) || shapes;
  const n = boxes ? formatNumber(measure.n?.images ?? 0) : formatNumber(measure.n);
  if (status === "measured" && isAnomalyCard(card)) {
    return t(named ? "ui.models.versions.measured_anomaly" : "ui.models.versions.measured_anomaly_bare", { value: rangeText(measure.auroc), normal: formatNumber(measure.normal), abnormal: formatNumber(measure.abnormal) });
  }
  if (status === "measured" && shapes) {
    const regions = measure.output === "region_probs";
    return t(regions ? "ui.models.versions.measured_regions" : "ui.models.versions.measured_masks", { value: rangeText(regions ? measure.miou : measure.map50), n });
  }
  const value = status === "measured" && measure.multi_label ? plainScore(measure.micro_f1) : rangeText(boxes ? measure.map50 : measure.macro_f1);
  if (status === "measured" && !named) {
    return t("ui.models.versions.measured_bare", { value, n });
  }
  if (status === "measured") {
    return t(measure.multi_label ? "ui.models.versions.measured_multi" : boxes ? "ui.models.versions.measured_boxes" : "ui.models.versions.measured", { value, n });
  }
  if (status === "not_enough_data" && isAnomalyCard(card)) {
    return t(short ? "ui.models.versions.not_enough_anomaly_short" : "ui.models.versions.not_enough_anomaly", { normal: formatNumber(measure.normal ?? 0), abnormal: formatNumber(measure.abnormal ?? 0), floor: formatNumber(measure.floor ?? 0) });
  }
  if (allLeftOut(measure)) {
    return t("ui.models.versions.left_out", { count: measure.similar_to_example, shown: formatNumber(measure.similar_to_example) });
  }
  return status === "not_enough_data" ? t("ui.models.versions.not_enough", { n }) : t("ui.models.versions.no_reference");
}
