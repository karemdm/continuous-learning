/**
 * The Evaluate page of a project (`#/p/<id>/evaluate`): first a summary (the plain verdict of the version shown and
 * the next step), then the reference set (how many images per class the models are
 * measured on), what a version measured on it (accuracy, macro-F1 and balanced accuracy with intervals, the recall of
 * each class, the confusion matrix; for a type of boxes mAP50, mAP50-95, recall and precision, the table per class
 * and the precision-recall curve), the same measure by group (tag, import batch, object size), for classification and
 * anomaly the Likely level on its coverage curve, and the learning curve across the versions. The version shown is the current one,
 * or the newest while none is current, and any other can be picked. It says "Not enough data" instead of a number
 * when the reference is too small, and never promotes a version: that is done in Models.
 * The markup is `<template id="view-evaluate">` in `index.html`.
 * @module pages/evaluate
 */

import { createBoxErrors } from "../components/boxes/box-errors.js";
import { foundOf, missesMost } from "../components/evaluate-anomaly.js";
import { createEvaluateOptions, readLeaveOut } from "../components/evaluate-options.js";
import { createThreshold, showThreshold } from "../components/evaluate-threshold.js";
import { measureAgain } from "../components/measure-again.js";
import { drawBoxMeasure } from "../components/evaluate-boxes.js";
import { createGroups, showGroups } from "../components/evaluate-groups.js";
import { createLikely, showLikely } from "../components/evaluate-likely.js";
import { drawMaskMeasure } from "../components/evaluate-masks.js";
import { ANOMALY_CURVE, BOX_CURVE, MULTI_CURVE, drawLearningCurve, shapeCurve } from "../components/learning-curve.js";
import { drawMeasure, drawReferenceSet, evaluateNext } from "../components/evaluate-measure.js";
import { drawMultiNote } from "../components/evaluate-multi.js";
import { verdictOf } from "../components/evaluate-verdict.js";
import { drawFlaggedReference } from "../components/mark-links.js";
import { reserveHref } from "../components/reserve-link.js";
import { drawTypeSoon, isTypeSoon } from "../components/type-soon.js";
import { versionName } from "../components/version-card.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatList, formatNumber } from "../shell/format.js";
import { icon } from "../shell/icons.js";
import { t } from "../shell/i18n.js";
import { learnsKind, visibleFamilies } from "../shell/families.js";
import { startLoading } from "../shell/loading.js";
import { allLeftOut, betterVersion, changedSinceText, curvePoints, isUnscored, keptSince, measureN, measureStatus, missingText, shortByNearCopies } from "../shell/measure.js";
import { labelableImages } from "../shell/progress.js";
import { modelsHref, projectHref } from "../shell/routes.js";
import { ANOMALY, BOX_TYPES, SHAPE_TYPES, isObjectType, labeledImportKey, typePath, withTypes } from "../shell/types.js";

/**
 * Read what the page shows.
 * @param {Object} project - the project with its types.
 * @param {Array<Object>} families - the family catalogue, already read (it says whether the type can learn).
 * @returns {Promise<Object>} `{base, families, info, suggesting, reference, labeled, leaveOut}` (`suggesting`: the
 *   current version, the one the suggestions come from: the pinned one, else the newest; `labeled`: the images a person labeled; `unlabeled`: the images nobody labeled yet, not counting the ones kept to measure, or null when unknown;
 *   `leaveOut`: the saved choice to leave difficult objects out, false for the other types).
 */
async function loadEvaluate(project, families) {
  const base = typePath(project.id, project.type);
  const quiet = { quiet: true };
  const [info, summary] = await Promise.all([api(`${base}/models`, quiet), api(`${base}/labels/summary`, quiet)]);
  const leaveOut = isObjectType(project.type) ? await readLeaveOut(base) : false;
  const suggesting = info.suggesting ?? null;
  // the images kept to measure are not left to label: they are counted apart (`reference`), as on the Overview
  const unlabeled = summary.unlabeled === undefined ? null : Math.max(0, labelableImages(summary.total_images, summary.reference?.total ?? 0) - (summary.labeled ?? 0));
  return { base, families, info, suggesting, reference: summary.reference, labeled: summary.labeled ?? 0, unlabeled, leaveOut };
}

/**
 * Draw the one empty state of a project with no images kept to measure: without them there is nothing to show in the
 * measure or the curve, so those sections are not drawn. The buttons sit on one row, the primary first: "Keep some to
 * measure" (the dialog that keeps a share of the labeled images) when the project has labeled images, else the import
 * dialog of Data, which is then the secondary.
 * @param {Object} project - the project with its types.
 * @param {number} labeled - the images a person labeled.
 * @returns {HTMLElement} the empty state, laid out as on every page.
 */
function drawNoReference(project, labeled) {
  return el(
    "section",
    { class: "empty evaluate-empty", "aria-labelledby": "evaluate-empty-title" },
    el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("tag")),
    el("h2", { id: "evaluate-empty-title", text: t("ui.evaluate.empty.title") }),
    el("p", { text: `${t("ui.evaluate.empty.text")} ${t("ui.evaluate.empty.ways")}` }),
    el(
      "div",
      { class: "empty-actions" },
      labeled > 0 ? el("a", { class: "btn btn-primary reserve-link", href: reserveHref(), text: t("ui.reference.reserve.button") }) : null,
      el("a", { class: labeled > 0 ? "btn btn-secondary" : "btn btn-primary", href: projectHref(project.id, "data", null, null, { import: "labeled" }), text: t(labeledImportKey(project.type)) }),
    ),
    el("a", { class: "btn btn-link", href: t("ui.evaluate.empty.how_url"), target: "_blank", rel: "noopener", text: t("ui.evaluate.empty.how") }),
  );
}

/**
 * Draw the state of a project whose type has no version yet: there is nothing to measure, so it says so and links to
 * Models, where a version is made.
 * @param {Object} project - the project with its types.
 * @returns {HTMLElement} the empty state, laid out as on every page.
 */
function drawNoVersions(project) {
  return el(
    "section",
    { class: "empty evaluate-empty", "aria-labelledby": "evaluate-none-title" },
    el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("evaluate")),
    el("h2", { id: "evaluate-none-title", text: t("ui.evaluate.none.title") }),
    el("p", { text: t("ui.evaluate.none.text") }),
    el("a", { class: "btn btn-primary", href: projectHref(project.id, "models"), text: t("ui.evaluate.none.go") }),
  );
}

/**
 * Give the classes of a measure of boxes that lack reference boxes: the headline is withheld for them, while the
 * other classes keep their own numbers.
 * @param {Object|undefined} measure - the measure of the version shown (`classes` with `enough`, for boxes).
 * @returns {string[]} the ids of the classes marked not enough.
 */
function lackingClasses(measure) {
  return measureStatus(measure) === "not_enough_data" ? (measure.classes ?? []).filter((item) => item.enough === false).map((item) => item.class) : [];
}

/**
 * Pick the sentence of the step that asks for more images kept to measure.
 * @param {Object|undefined} measure - the measure of the version shown.
 * @param {string[]} short - the classes below the floor once the near-duplicates of an example are left out.
 * @param {string} type - the annotation type (only the types of objects count reference boxes).
 * @param {string} missing - what is missing to measure (`missingText`), or "" when unknown.
 * @returns {string} the i18n key.
 */
function reserveKey(measure, short, type, missing) {
  if (allLeftOut(measure)) {
    return "ui.evaluate.next.reserve_other";
  }
  if (isObjectType(type) && short.length === 0 && lackingClasses(measure).length > 0) {
    return "ui.evaluate.next.reserve_boxes";
  }
  if (short.length > 0) {
    return "ui.evaluate.next.reserve_near";
  }
  return missing ? "ui.evaluate.next.reserve_missing" : "ui.evaluate.next.reserve";
}

/**
 * Give the values of the sentence on the classes short because of near-duplicates.
 * @param {Object} project - the project (its classes name the short ones).
 * @param {Object|undefined} measure - the measure of the version shown.
 * @param {string[]} short - the ids of the short classes.
 * @returns {{classes: string, count: number, left: string, floor: string}} the values.
 */
function nearParams(project, measure, short) {
  const names = new Map((project.classes ?? []).map((item) => [item.id, item.name]));
  const lacking = short.length > 0 ? short : lackingClasses(measure);
  return { classes: formatList(lacking.map((id) => names.get(id) ?? id)), count: lacking.length, left: formatNumber(measure?.similar_to_example ?? 0), missing: missingText(measure, Object.fromEntries(names)), floor: formatNumber(measure?.floor ?? 0) };
}

/**
 * Draw the summary band at the top of Evaluate: the plain verdict of the version shown (with a caution when it is
 * perfect), then the next step.
 * @param {Object} project - the project.
 * @param {Object} card - the version shown.
 * @param {number|null} suggesting - the version the suggestions come from.
 * @param {Array<Object>} cards - every version.
 * @param {{total: number, per_class?: Object<string, number>, same_video?: number}|null} kept - the images kept to
 *   measure now (`labels/summary`; `same_video`: the ones in a segment of a video cut into segments), or null when
 *   unknown.
 * @param {number|null} unlabeled - the images nobody labeled yet, or null when unknown (none: the step to label more
 *   images leads to the images kept to measure instead, the only ones left to add as examples).
 * @returns {HTMLElement} the band.
 */
function drawNext(project, card, suggesting, cards, kept, unlabeled) {
  const reference = kept?.total ?? null;
  const measured = cards.filter((item) => measureStatus(item.measure ?? { status: "none" }) === "measured").length;
  // a measure with images but nothing to score would not get better with more images kept to measure
  const status = isUnscored(card.measure) ? "unscored" : measureStatus(card.measure ?? { status: "none" });
  const missed = status === "measured" && missesMost(card.measure);
  // a classification or anomaly version is measured only when it learns (an anomaly threshold is chosen on the images
  // kept to measure): images kept since need a new version (the ones it left out as near-duplicates were there)
  const newer = !isObjectType(project.type) && !allLeftOut(card.measure) && keptSince(card.measure, reference);
  const short = shortByNearCopies(card.measure, kept?.per_class ?? {});
  const params = nearParams(project, card.measure, short);
  const step = evaluateNext({ status, shown: card.number, current: suggesting, measured, missed, newer });
  // the sentence, the address and the button of each step
  const target = {
    learn_again: ["ui.evaluate.next.learn_again", modelsHref(project.id, "train"), "ui.evaluate.next.open_train"],
    reserve: [reserveKey(card.measure, short, project.type, params.missing), reserveHref(), "ui.evaluate.next.open_data"],
    missed: ["ui.evaluate.next.missed", projectHref(project.id, "label"), "ui.next.open_label"],
    current: ["ui.evaluate.next.current", modelsHref(project.id, "versions"), "ui.evaluate.next.open_versions"],
    label: unlabeled === 0 && reference > 0
      ? ["ui.evaluate.next.use_kept", projectHref(project.id, "data"), "ui.goal.use_kept"]
      : ["ui.evaluate.next.label", projectHref(project.id, "label"), "ui.next.open_label"],
    compare: ["ui.evaluate.next.compare", modelsHref(project.id, "versions"), "ui.evaluate.next.open_versions"],
  }[step];
  const verdict = verdictOf(card, SHAPE_TYPES.has(project.type));
  const said = verdict ? [el("p", { class: "evaluate-verdict", text: verdict.text }), verdict.perfect ? el("p", { class: "notice-inline", role: "note", text: t("ui.evaluate.verdict.perfect") }) : null] : [];
  // frames kept to measure from a video cut into segments: the examples may come from the same video
  if (verdict && (kept?.same_video ?? 0) > 0) {
    said.push(el("p", { class: "notice-inline", role: "note", text: t("ui.evaluate.verdict.same_video") }));
  }
  // the current version, when another one measures clearly better on the same images kept to measure (it then
  // replaces the line that says to compare, so the advice comes once)
  const better = card.number === suggesting ? betterVersion(cards, suggesting) : null;
  if (better) {
    said.push(el("p", { class: "notice-inline", role: "note", text: t("ui.evaluate.better", { better: better.number, model: card.number, value: formatDecimal(better.value, 2), own: formatDecimal(better.own, 2) }) }));
  }
  return el(
    "section",
    { class: "next-step evaluate-next", "aria-labelledby": "evaluate-next-title" },
    el("div", { class: "next-step-text" }, el("h2", { class: "section-title", id: "evaluate-next-title", text: t("ui.evaluate.summary.title") }), ...said, better && step === "compare" ? null : el("p", { text: t(target[0], { model: card.number, n: measureN(card.measure), kept: reference ?? 0, ...params, ...foundOf(card) }) })),
    el("div", { class: "next-step-actions" }, el("a", { class: "btn btn-secondary", href: target[1], text: t(target[2]) })),
  );
}

/**
 * Measure a version again, then read it and draw the page once more.
 * @param {Object} s - the state of the sections.
 * @param {Object} card - the version shown.
 * @returns {Promise<void>} settles when the page is drawn again, or at once when nothing was measured.
 */
async function remeasure(s, card) {
  const made = await measureAgain({ base: s.data.base, number: card.number, host: s.errorsHost, signal: s.signal });
  if (made) {
    const fresh = await api(`${s.data.base}/models/${card.number}`, { quiet: true });
    s.cards.splice(s.cards.findIndex((item) => item.number === card.number), 1, fresh);
    s.groups.cache.clear();  // a new measure changes the groups too
    paintMeasure(s);
  }
}

/**
 * Open the list of the box errors of a version.
 * @param {Object} s - the state of the sections.
 * @param {Object} card - the version shown.
 * @param {string} [classId] - the class to start on (anything else means all of them).
 */
function openErrors(s, card, classId = "") {
  const errors = createBoxErrors({ base: s.data.base, number: card.number, classes: s.project.classes, classId: typeof classId === "string" ? classId : "" });
  s.errorsHost.replaceChildren(errors.element);
  errors.open();
  errors.element.scrollIntoView({ block: "start" });
}

/**
 * Write the line under the title: what the version shown was measured on, or that it learned from every image kept to
 * measure (rather than "measured on 0 images"), and whether images changed role or were excluded since.
 * @param {Object} card - the version shown.
 * @param {string} key - the line of a measured version.
 * @param {Object} params - its parameters.
 * @returns {string} the line.
 */
function subtitle(card, key, params) {
  const line = allLeftOut(card.measure) ? t("ui.evaluate.model_left_out", { model: card.number }) : t(key, params);
  return [line, changedSinceText(card)].filter(Boolean).join(". ");
}

/**
 * Draw the measure of the version picked.
 * @param {Object} s - the state of the sections.
 */
function paintMeasure(s) {
  const { cards, project, data, groups, likely, threshold } = s;
  const card = cards.find((item) => item.number === s.shown);
  s.nextHost.replaceChildren(...(card ? [drawNext(project, card, data.suggesting, cards, data.reference ?? null, data.unlabeled)] : []));
  if (!card) {
    s.subtitle.textContent = "";
    s.measure.replaceChildren(el("p", { class: "muted", text: t("ui.evaluate.no_versions") }));
    return;
  }
  if (!project.multi_label) {
    showGroups(groups, card);
  }
  if (s.shapes) {
    const kept = { model: card.number, images: formatNumber(card.measure?.n?.images ?? 0) };
    s.subtitle.textContent = isUnscored(card.measure) ? t("ui.evaluate.mask.model_unscored", kept) : subtitle(card, "ui.evaluate.mask.model_on", kept);
    s.errorsHost.replaceChildren();
    s.measure.replaceChildren(drawMaskMeasure(card, project.classes, { base: data.base, dataHref: s.dataHref, reference: data.reference?.total ?? null, onMeasure: () => remeasure(s, card), leaveOut: data.leaveOut }));
    return;
  }
  if (s.boxes) {
    s.subtitle.textContent = subtitle(card, "ui.evaluate.box.model_on", { model: card.number, images: formatNumber(card.measure?.n?.images ?? 0) });
    s.errorsHost.replaceChildren();
    s.errorsButton.onclick = () => openErrors(s, card);
    s.errorsButton.hidden = measureStatus(card.measure ?? { status: "none" }) === "none";
    s.measure.replaceChildren(drawBoxMeasure(card, project.classes, { reference: data.reference?.total ?? null, dataHref: s.dataHref, onErrors: (classId) => openErrors(s, card, classId), onMeasure: () => remeasure(s, card), leaveOut: data.leaveOut }));
    return;
  }
  const kept = { model: card.number, n: card.measure?.n ?? 0 };
  s.subtitle.textContent = measureStatus(card.measure) === "not_enough_data" ? t("ui.evaluate.model_not_enough", kept) : subtitle(card, "ui.evaluate.model_on", kept);
  if (!project.multi_label) {
    showLikely(likely, card, cards);
  }
  if (threshold) {
    showThreshold(threshold, card);
  }
  s.measure.replaceChildren(drawMeasure(card, project.classes, s.view, () => paintMeasure(s)));
}

/**
 * Mount the sections.
 * @param {HTMLElement} root - the page.
 * @param {Object} project - the project with its types.
 * @param {Object} data - what `loadEvaluate` read.
 * @param {AbortSignal} signal - aborting it stops what a job card follows.
 */
function mountEvaluate(root, project, data, signal) {
  const cards = data.info.models;
  const body = root.querySelector("#evaluate-body");
  if (cards.length === 0) {
    body.replaceChildren(drawNoVersions(project));
    return;
  }
  if (!data.reference?.total) {
    body.replaceChildren(drawNoReference(project, data.labeled));
    return;
  }
  const shapes = SHAPE_TYPES.has(project.type);
  const boxes = BOX_TYPES.has(project.type);
  const objects = boxes || shapes;
  const s = {
    cards, project, data, signal, shapes, boxes,
    view: { mode: "counts" },
    shown: cards.find((card) => card.number === data.suggesting)?.number ?? cards[0]?.number ?? null,
    measure: el("div", { class: "eval-body" }),
    subtitle: el("p", { class: "muted" }),
    errorsHost: el("div", { class: "errors-host" }),
    errorsButton: el("button", { type: "button", class: "btn btn-ghost btn-sm", hidden: true }, icon("eye"), el("span", { text: t("ui.evaluate.errors.see") })),
    dataHref: reserveHref(),
    nextHost: el("div", { class: "evaluate-next-host" }),
    groups: createGroups(project, data.base),
    likely: objects ? null : createLikely(project, data.base),  // the Likely level of classification and anomaly
    threshold: project.type === ANOMALY ? createThreshold(data.base) : null,  // the threshold chosen by a goal
  };
  const select = el("select", { class: "input", id: "evaluate-model", onchange: (event) => pickVersion(s, event.target) }, ...cards.map((card) => el("option", { value: String(card.number), text: `m${card.number} · ${versionName(card, data.families)}${card.number === data.suggesting ? ` · ${t("ui.models.versions.current")}` : ""}` })));
  if (s.shown !== null) {
    select.value = String(s.shown);
  }
  const flagLine = el("p", { class: "muted mark-line", role: "note", hidden: true });  // images kept to measure that are flagged
  const options = objects ? createEvaluateOptions(data.base, data.leaveOut, (value) => leaveOutChanged(s, value), shapes) : null;
  drawFlaggedReference(flagLine, project);
  const { subtitle, errorsButton, errorsHost, groups, likely, threshold, measure, nextHost } = s;

  const referenceBody = objects ? el("p", { text: t("ui.evaluate.reference.total", { count: data.reference.total, shown: formatNumber(data.reference.total) }) }) : drawReferenceSet(data.reference, project.classes);
  const referenceSection = el("section", { class: "models-section", "aria-labelledby": "evaluate-reference-title" }, el("h2", { id: "evaluate-reference-title", text: t(objects ? "ui.evaluate.box.reference_title" : "ui.evaluate.reference.title") }), referenceBody);
  const modelSection = el("section", { class: "models-section", "aria-labelledby": "evaluate-model-title" }, el("div", { class: "eval-head" }, el("div", {}, el("h2", { id: "evaluate-model-title", text: t("ui.evaluate.measure.title") }), subtitle), cards.length > 0 ? el("div", { class: "field eval-pick" }, el("label", { class: "field-label", for: "evaluate-model", text: t("ui.evaluate.model") }), select) : null, boxes ? errorsButton : null), ...(options ? [options.element] : []), flagLine, measure);
  const shape = shapes ? shapeCurve(cards, data.suggesting) : null;
  const points = curvePoints(shape ? shape.cards : cards, data.suggesting, data.families);
  const texts = shape ? shape.texts : boxes ? BOX_CURVE : project.type === ANOMALY ? ANOMALY_CURVE : project.multi_label ? MULTI_CURVE : undefined;
  const curveSection = el("section", { class: "models-section", "aria-labelledby": "evaluate-curve-title" }, el("h2", { id: "evaluate-curve-title", text: t("ui.evaluate.curve.heading") }), points.length > 0 ? drawLearningCurve(points, texts) : el("p", { class: "muted", text: t("ui.evaluate.curve.none") }));
  // several classes per image: the groups do not apply and the Likely level follows its own rule, each says so
  const groupsCard = project.multi_label ? drawMultiNote("evaluate-groups-title", "ui.evaluate.groups.title", "ui.evaluate.multi.groups_none") : groups.element;
  const likelyCard = project.multi_label ? drawMultiNote("evaluate-likely-title", "ui.likely.title", "ui.evaluate.multi.likely_rule") : likely?.element;
  body.replaceChildren(nextHost, ...(objects && cards.length > 0 ? [] : [referenceSection]), modelSection, ...(threshold ? [threshold.element] : []), errorsHost, groupsCard, ...(likely ? [likelyCard] : []), curveSection);
  paintMeasure(s);
}

/**
 * Show another version in the measure, after the person picked it.
 * @param {Object} s - the state of the sections.
 * @param {HTMLSelectElement} select - the picker.
 */
function pickVersion(s, select) {
  s.shown = Number(select.value);
  paintMeasure(s);
}

/**
 * Draw the measure again after the choice to leave difficult objects out changed.
 * @param {Object} s - the state of the sections.
 * @param {boolean} value - the new choice.
 */
function leaveOutChanged(s, value) {
  s.data.leaveOut = value;
  s.groups.cache.clear();  // the groups follow the choice
  paintMeasure(s);
}

/**
 * Read the project and the families, then draw the page (or the notice when the type cannot learn yet).
 * @param {HTMLElement} root - the page.
 * @param {Object} shown - the project shown (id only).
 * @param {AbortSignal} signal - aborting it stops the page.
 * @param {Array} answer - `[project, families answer]`.
 * @returns {Promise<void>} settles when the page is drawn.
 */
async function drawPage(root, shown, signal, [project, answer]) {
  const loading = root.querySelector("#evaluate-loading");
  const families = visibleFamilies(answer);
  if (!learnsKind(families, project.type)) {  // no learning family for the type: its models route is not called
    if (!signal.aborted) {
      loading.hidden = true;
      root.querySelector("#evaluate-body").replaceChildren(drawTypeSoon(shown.id, "evaluate"));
    }
    return;
  }
  const data = await loadEvaluate(project, families);
  if (signal.aborted) {
    return;
  }
  loading.hidden = true;
  mountEvaluate(root, project, data, signal);
}

/**
 * Show why the page could not be drawn.
 * @param {HTMLElement} root - the page.
 * @param {Object} shown - the project shown (id only).
 * @param {AbortSignal} signal - aborting it ends the page, so nothing is shown.
 * @param {Error} error - what went wrong.
 */
function failPage(root, shown, signal, error) {
  if (signal.aborted) {
    return;
  }
  if (error.status === 404 && error.code === "project_not_found") {
    setCurrentProject(null);
    return;
  }
  root.querySelector("#evaluate-loading").hidden = true;
  if (isTypeSoon(error)) {  // models of this type come later: a notice with links, not an error
    root.querySelector("#evaluate-body").replaceChildren(drawTypeSoon(shown.id, "evaluate"));
    return;
  }
  root.querySelector("#evaluate-error-text").textContent = errorText(error);
  root.querySelector("#evaluate-error").hidden = false;
}

/**
 * Show the Evaluate page.
 * @param {HTMLElement} root - the element that holds the cloned `view-evaluate` template.
 * @param {Function} restart - draws the page again (the type or the project changed).
 * @returns {Function} stops what the page started.
 */
export function showEvaluate(root, restart) {
  const controller = new AbortController();
  const { signal } = controller;
  const shown = currentProject();
  document.addEventListener("cl:project", () => {
    if ((currentProject()?.id ?? null) !== (shown?.id ?? null)) {
      restart();
    }
  }, { signal });
  const loading = root.querySelector("#evaluate-loading");
  const stopLoading = startLoading(loading, "cards", restart, 0);
  Promise.all([api(`/api/projects/${shown.id}`, { quiet: true }).then(withTypes), api("/api/families", { quiet: true })])
    .then((answer) => drawPage(root, shown, signal, answer))
    .catch((error) => failPage(root, shown, signal, error));
  return () => {
    stopLoading();
    controller.abort();
  };
}
