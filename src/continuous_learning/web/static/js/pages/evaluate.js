/**
 * The Evaluate page of a project (`#/p/<id>/evaluate`): the reference set (how many images per class the models are
 * measured on), what a version measured on it (accuracy, macro-F1 and balanced accuracy with intervals, the recall of
 * each class, the confusion matrix; for a type of boxes mAP50, mAP50-95, recall and precision, the table per class
 * and the precision-recall curve), the same measure by group (tag, import batch, object size), for classification and
 * anomaly the Likely level on its coverage curve, and the learning curve across the versions. The version shown is the current one,
 * or the newest while none is current, and any other can be picked. It says "Not enough data" instead of a number
 * when the reference is too small, and never promotes a version: that is done in Models.
 * The markup is `<template id="view-evaluate">` in `index.html`.
 * @module pages/evaluate
 */

import { createBoxErrors } from "../components/box-errors.js";
import { foundOf, missesMost } from "../components/evaluate-anomaly.js";
import { createEvaluateOptions, readLeaveOut } from "../components/evaluate-options.js";
import { createThreshold, showThreshold } from "../components/evaluate-threshold.js";
import { measureAgain } from "../components/measure-again.js";
import { drawBoxMeasure } from "../components/evaluate-boxes.js";
import { createGroups, showGroups } from "../components/evaluate-groups.js";
import { createLikely, showLikely } from "../components/evaluate-likely.js";
import { drawMaskMeasure } from "../components/evaluate-masks.js";
import { ANOMALY_CURVE, BOX_CURVE, drawLearningCurve } from "../components/learning-curve.js";
import { drawMeasure, drawReferenceSet, evaluateNext } from "../components/evaluate-measure.js";
import { drawFlaggedReference } from "../components/mark-links.js";
import { reserveHref } from "../components/reserve-link.js";
import { drawTypeSoon, isTypeSoon } from "../components/type-soon.js";
import { versionName } from "../components/version-card.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { icon } from "../shell/icons.js";
import { t } from "../shell/i18n.js";
import { learnsKind, visibleFamilies } from "../shell/families.js";
import { startLoading } from "../shell/loading.js";
import { curvePoints, isUnscored, measureStatus } from "../shell/measure.js";
import { modelsHref, projectHref } from "../shell/routes.js";
import { ANOMALY, BOX_TYPES, SHAPE_TYPES, isObjectType, typePath, withTypes } from "../shell/types.js";

/** The least reference images a class needs to be measured (the same floor as the server's). */
const FLOOR = 10;

/**
 * Read what the page shows.
 * @param {Object} project - the project with its types.
 * @param {Array<Object>} families - the family catalogue, already read (it says whether the type can learn).
 * @returns {Promise<Object>} `{base, families, info, current, suggesting, reference, labeled, leaveOut}` (`suggesting`:
 *   the version the suggestions come from, the current one else the newest; `labeled`: the images a person labeled;
 *   `leaveOut`: the saved choice to leave difficult objects out, false for the other types).
 */
async function loadEvaluate(project, families) {
  const base = typePath(project.id, project.type);
  const quiet = { quiet: true };
  const [info, current, summary] = await Promise.all([api(`${base}/models`, quiet), api(`${base}/models/current`, quiet), api(`${base}/labels/summary`, quiet)]);
  const leaveOut = isObjectType(project.type) ? await readLeaveOut(base) : false;
  const suggesting = info.suggesting ?? null;
  return { base, families, info, current: current.current, suggesting, reference: summary.reference, labeled: summary.labeled ?? 0, leaveOut };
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
  const boxes = isObjectType(project.type);
  return el(
    "section",
    { class: "empty evaluate-empty", "aria-labelledby": "evaluate-empty-title" },
    el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("tag")),
    el("h2", { id: "evaluate-empty-title", text: t("ui.evaluate.empty.title") }),
    el("p", { text: t(boxes ? "ui.evaluate.empty.text_boxes" : "ui.evaluate.empty.text") }),
    el("p", { class: "muted", text: t("ui.evaluate.empty.ways") }),
    el(
      "div",
      { class: "empty-actions" },
      labeled > 0 ? el("a", { class: "btn btn-primary reserve-link", href: reserveHref(), text: t("ui.reference.reserve.button") }) : null,
      el("a", { class: labeled > 0 ? "btn btn-secondary" : "btn btn-primary", href: projectHref(project.id, "data", null, null, { import: "labeled" }), text: t(boxes ? "ui.evaluate.empty.import_boxes" : "ui.evaluate.empty.import") }),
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
    el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("layers")),
    el("h2", { id: "evaluate-none-title", text: t("ui.evaluate.none.title") }),
    el("p", { text: t("ui.evaluate.none.text") }),
    el("a", { class: "btn btn-primary", href: projectHref(project.id, "models"), text: t("ui.evaluate.none.go") }),
  );
}

/**
 * Draw the next-step band at the end of Evaluate.
 * @param {Object} project - the project.
 * @param {Object} card - the version shown.
 * @param {number|null} suggesting - the version the suggestions come from.
 * @param {Array<Object>} cards - every version.
 * @returns {HTMLElement} the band.
 */
function drawNext(project, card, suggesting, cards) {
  const measured = cards.filter((item) => measureStatus(item.measure ?? { status: "none" }) === "measured").length;
  // a measure with images but nothing to score would not get better with more images kept to measure
  const status = isUnscored(card.measure) ? "unscored" : measureStatus(card.measure ?? { status: "none" });
  const missed = status === "measured" && missesMost(card.measure);
  const step = evaluateNext({ status, shown: card.number, current: suggesting, measured, missed });
  // the sentence, the address and the button of each step
  const target = {
    reserve: ["ui.evaluate.next.reserve", reserveHref(), "ui.evaluate.next.open_data"],
    missed: ["ui.evaluate.next.missed", projectHref(project.id, "label"), "ui.next.open_label"],
    current: ["ui.evaluate.next.current", modelsHref(project.id, "versions"), "ui.evaluate.next.open_versions"],
    label: ["ui.evaluate.next.label", projectHref(project.id, "label"), "ui.next.open_label"],
    compare: ["ui.evaluate.next.compare", modelsHref(project.id, "versions"), "ui.evaluate.next.open_versions"],
  }[step];
  return el(
    "section",
    { class: "next-step evaluate-next", "aria-labelledby": "evaluate-next-title" },
    el("div", { class: "next-step-text" }, el("h2", { class: "section-title", id: "evaluate-next-title", text: t("ui.next.title") }), el("p", { text: t(target[0], { model: card.number, ...foundOf(card) }) })),
    el("div", { class: "next-step-actions" }, el("a", { class: "btn btn-secondary", href: target[1], text: t(target[2]) })),
  );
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
  const view = { mode: "counts" };
  let shown = cards.find((card) => card.number === data.suggesting)?.number ?? cards[0]?.number ?? null;
  const body = root.querySelector("#evaluate-body");
  if (cards.length === 0) {
    body.replaceChildren(drawNoVersions(project));
    return;
  }
  if (!data.reference?.total) {
    body.replaceChildren(drawNoReference(project, data.labeled));
    return;
  }
  const select = el("select", { class: "input", id: "evaluate-model", onchange: () => {
    shown = Number(select.value);
    paintMeasure();
  } }, ...cards.map((card) => el("option", { value: String(card.number), text: `m${card.number} · ${versionName(card, data.families)}${card.number === data.current ? ` · ${t("ui.models.versions.current")}` : ""}` })));
  if (shown !== null) {
    select.value = String(shown);
  }
  const measure = el("div", { class: "eval-body" });
  const subtitle = el("p", { class: "muted" });
  const shapes = SHAPE_TYPES.has(project.type);
  const boxes = BOX_TYPES.has(project.type);
  const objects = boxes || shapes;
  const errorsHost = el("div", { class: "errors-host" });
  const errorsButton = el("button", { type: "button", class: "btn btn-ghost btn-sm", hidden: true }, icon("eye"), el("span", { text: t("ui.evaluate.errors.see") }));
  const dataHref = reserveHref();
  const nextHost = el("div", { class: "evaluate-next-host" });
  const flagLine = el("p", { class: "muted mark-line", role: "note", hidden: true });  // images kept to measure that are flagged
  const groups = createGroups(project, data.base);
  const options = objects ? createEvaluateOptions(data.base, data.leaveOut, (value) => {
    data.leaveOut = value;
    groups.cache.clear();  // the groups follow the choice
    paintMeasure();
  }, shapes) : null;
  const likely = objects ? null : createLikely(project, data.base);  // the Likely level of classification and anomaly
  const threshold = project.type === ANOMALY ? createThreshold(data.base) : null;  // the threshold chosen by a goal
  drawFlaggedReference(flagLine, project);

  /**
   * Draw the measure of the version picked.
   */
  function paintMeasure() {
    const card = cards.find((item) => item.number === shown);
    nextHost.replaceChildren(...(card ? [drawNext(project, card, data.suggesting, cards)] : []));
    if (!card) {
      subtitle.textContent = "";
      measure.replaceChildren(el("p", { class: "muted", text: t("ui.evaluate.no_versions") }));
      return;
    }
    showGroups(groups, card);
    if (shapes) {
      const kept = { model: card.number, images: formatNumber(card.measure?.n?.images ?? 0) };
      subtitle.textContent = isUnscored(card.measure) ? t("ui.evaluate.mask.model_unscored", kept) : t("ui.evaluate.mask.model_on", kept);
      errorsHost.replaceChildren();
      const onMeasure = async () => {
        const made = await measureAgain({ base: data.base, number: card.number, host: errorsHost, signal });
        if (made) {
          const fresh = await api(`${data.base}/models/${card.number}`, { quiet: true });
          cards.splice(cards.findIndex((item) => item.number === card.number), 1, fresh);
          groups.cache.clear();  // a new measure changes the groups too
          paintMeasure();
        }
      };
      measure.replaceChildren(drawMaskMeasure(card, project.classes, { base: data.base, dataHref, reference: data.reference?.total ?? null, onMeasure, leaveOut: data.leaveOut }));
      return;
    }
    if (boxes) {
      subtitle.textContent = t("ui.evaluate.box.model_on", { model: card.number, images: formatNumber(card.measure?.n?.images ?? 0) });
      errorsHost.replaceChildren();
      const onErrors = (classId = "") => {
        const view = createBoxErrors({ base: data.base, number: card.number, classes: project.classes, classId: typeof classId === "string" ? classId : "" });
        errorsHost.replaceChildren(view.element);
        view.open();
        view.element.scrollIntoView({ block: "start" });
      };
      const onMeasure = async () => {
        const made = await measureAgain({ base: data.base, number: card.number, host: errorsHost, signal });
        if (made) {
          const fresh = await api(`${data.base}/models/${card.number}`, { quiet: true });
          cards.splice(cards.findIndex((item) => item.number === card.number), 1, fresh);
          groups.cache.clear();  // a new measure changes the groups too
          paintMeasure();
        }
      };
      errorsButton.onclick = () => onErrors();
      errorsButton.hidden = measureStatus(card.measure ?? { status: "none" }) === "none";
      measure.replaceChildren(drawBoxMeasure(card, project.classes, { reference: data.reference?.total ?? null, dataHref, onErrors, onMeasure, leaveOut: data.leaveOut }));
      return;
    }
    subtitle.textContent = t("ui.evaluate.model_on", { model: card.number, n: card.measure?.n ?? 0 });
    showLikely(likely, card);
    if (threshold) {
      showThreshold(threshold, card);
    }
    measure.replaceChildren(drawMeasure(card, project.classes, view, paintMeasure));
  }

  const referenceBody = objects ? el("p", { text: t("ui.evaluate.reference.total", { count: data.reference.total, shown: formatNumber(data.reference.total) }) }) : drawReferenceSet(data.reference, project.classes, FLOOR);
  const referenceSection = el("section", { class: "models-section", "aria-labelledby": "evaluate-reference-title" }, el("h2", { id: "evaluate-reference-title", text: t(objects ? "ui.evaluate.box.reference_title" : "ui.evaluate.reference.title") }), referenceBody);
  const modelSection = el("section", { class: "models-section", "aria-labelledby": "evaluate-model-title" }, el("div", { class: "eval-head" }, el("div", {}, el("h2", { id: "evaluate-model-title", text: t("ui.evaluate.measure.title") }), subtitle), cards.length > 0 ? el("div", { class: "field eval-pick" }, el("label", { class: "field-label", for: "evaluate-model", text: t("ui.evaluate.model") }), select) : null, boxes ? errorsButton : null), ...(options ? [options.element] : []), flagLine, measure);
  const points = shapes ? [] : curvePoints(cards, data.current, data.families);
  const curveSection = el("section", { class: "models-section", "aria-labelledby": "evaluate-curve-title" }, el("h2", { id: "evaluate-curve-title", text: t("ui.evaluate.curve.heading") }), points.length > 0 ? drawLearningCurve(points, boxes ? BOX_CURVE : project.type === ANOMALY ? ANOMALY_CURVE : undefined) : el("p", { class: "muted", text: t("ui.evaluate.curve.none") }));
  body.replaceChildren(...(objects && cards.length > 0 ? [] : [referenceSection]), modelSection, ...(threshold ? [threshold.element] : []), errorsHost, groups.element, ...(likely ? [likely.element] : []), ...(shapes ? [] : [curveSection]), nextHost);
  paintMeasure();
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
    .then(async ([project, answer]) => {
      root.querySelector("#evaluate-project").textContent = project.name;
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
    })
    .catch((error) => {
      if (signal.aborted) {
        return;
      }
      if (error.status === 404 && error.code === "project_not_found") {
        setCurrentProject(null);
        return;
      }
      loading.hidden = true;
      if (isTypeSoon(error)) {  // models of this type come later: a notice with links, not an error
        root.querySelector("#evaluate-body").replaceChildren(drawTypeSoon(shown.id, "evaluate"));
        return;
      }
      root.querySelector("#evaluate-error-text").textContent = errorText(error);
      root.querySelector("#evaluate-error").hidden = false;
    });
  return () => {
    stopLoading();
    controller.abort();
  };
}
