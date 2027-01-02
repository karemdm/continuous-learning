/**
 * Models > Versions: the table of the versions of the type (family and size, examples, when it was made, the
 * reference macro-F1 with its interval and n, which one is current and the note a person kept), the card of the one
 * opened, and the comparison of two. Making a version current always asks first and is never done by itself.
 * @module components/version-list
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDate, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { betterVersion } from "../shell/measure.js";
import { projectJobs } from "../shell/poll.js";
import { projectHref } from "../shell/routes.js";
import { CLASSIFICATION, SHAPE_TYPES, isObjectType } from "../shell/types.js";
import { createComparePanel, partnerOf } from "./compare-panel.js";
import { createUnknownPanel } from "./unknown-panel.js";
import { megabytesText, weightsLoaded } from "./learn-texts.js";
import { createWeightsClear } from "./weights-clear.js";
import { confirmMakeCurrent, deleteVersionDialog, makeCurrent, openModelExport, predictCurrent, resumeModelExports, writesSuggestions } from "./version-actions.js";
import { drawVersionCard, isAnomalyCard, referenceCell, versionName } from "./version-card.js";
import { openVersionData, resumeVersionData } from "./version-data.js";
import { editNote, noteLine, readNotes } from "./version-note.js";

/**
 * Create the Versions tab.
 * @param {Object} ctx - what the page knows (`project`, `base`, `signal`, `families`, `info`, `current`, `reload`,
 *   `openTrain`).
 * @returns {{element: HTMLElement, repaint: Function, open: Function}} the tab, a function that draws it again and one
 *   that opens the card of a version.
 */
export function createVersionList(ctx) {
  const s = { ctx, opened: null, predicting: null, rounds: new Map(), notes: new Map(), view: { open: false } };
  s.empty = el("section", { class: "empty" }, el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("queue")), el("h2", { text: t("ui.models.versions.empty_title") }), el("p", { text: t("ui.models.versions.empty_text") }), el("button", { type: "button", class: "btn btn-primary", text: t("ui.models.runs.empty_button"), onclick: () => ctx.openTrain() }));
  // one line says what a version is, apart from the run that made it; the banner says which one suggests
  s.intro = el("p", { class: "versions-line", hidden: true, text: t("ui.models.versions.intro") });
  s.banner = el("p", { class: "versions-line", hidden: true });
  s.table = el("div", { class: "table-frame versions-table" });
  s.detail = el("div", { class: "master-detail-side" });
  // the same two-column structure as Runs: the table on the left, the card of the selected version beside it
  s.body = el("div", { class: "master-detail" }, el("div", { class: "master-detail-list" }, s.intro, s.banner, s.table), s.detail);
  s.compare = createComparePanel(ctx);
  s.weights = createWeightsClear(() => ctx.info().models.length > 0);
  // the report of "Don't know" images exists only for classification: no request for the other types
  s.unknown = ctx.project.type === CLASSIFICATION ? createUnknownPanel({ project: ctx.project }) : null;
  s.actions = {
    makeCurrent: (number) => ask(s, number),
    predict: (number) => predict(s, number),
    export: (number) => openModelExport(ctx, number),
    exportData: (number) => openVersionData(ctx, number),
    remove: (number) => deleteVersionDialog(ctx, number),
    compare: (number) => compareWith(s, number),
  };
  const element = el("div", { class: "runs" }, s.empty, s.body, s.compare.element, s.weights.element, ...(s.unknown ? [s.unknown.element] : []));
  paint(s);
  readRounds(s);
  refreshNotes(s);
  s.weights.refresh();
  resumeExports(ctx);
  return { element, repaint: () => repaint(s), open: (number) => openVersion(s, number) };
}

/**
 * Follow again the exports of a version (ONNX, its data) that a reload left without a page to report them.
 * @param {Object} ctx - what the page knows (`project`, `signal`).
 */
function resumeExports(ctx) {
  projectJobs(ctx.project.id).then((jobs) => {
    resumeModelExports(ctx, jobs);
    resumeVersionData(ctx, jobs);
  }, () => undefined);
}

/**
 * Ask, then make a version current.
 * @param {Object} s - the state of the tab.
 * @param {number} number - the version.
 * @returns {Promise<void>} resolves when it is done or was not confirmed.
 */
async function ask(s, number) {
  const card = s.ctx.info().models.find((item) => item.number === number);
  const writes = writesSuggestions(card);
  const confirmed = await confirmMakeCurrent({ number, current: suggestingNow(s.ctx), answers: writes });
  if (confirmed) {
    await makeCurrent(s.ctx, number, writes);
  }
}

/**
 * Run the current fine-tuned version again.
 * @param {Object} s - the state of the tab.
 * @param {number} number - the version.
 * @returns {Promise<void>} resolves when the job ended.
 */
async function predict(s, number) {
  s.predicting = { busy: true, text: t("ui.models.predict.working") };
  paint(s);
  await predictCurrent(s.ctx, number, (job) => showPrediction(s, job));
  s.predicting = null;
  paint(s);
}

/**
 * Show how far the run of the current version got.
 * @param {Object} s - the state of the tab.
 * @param {Object} job - the job of the run.
 */
function showPrediction(s, job) {
  s.predicting = { busy: true, text: predictionText(job.progress) };
  paint(s);
}

/**
 * Say how far a run got: the weights still downloading are counted in MB, never in images.
 * @param {{done?: number, total?: number, unit?: string}|undefined} progress - the progress of the job.
 * @returns {string} for example "Suggesting: 2 of 31", "Downloading the model weights: 45 of 156 MB", or the
 *   plain working line before the job counts.
 */
function predictionText(progress) {
  const total = progress?.total ?? 0;
  if (total <= 0) {
    return t("ui.models.predict.working");
  }
  if (progress.unit !== "bytes") {
    return t("ui.models.predict.progress", { done: formatNumber(progress.done), total: formatNumber(total) });
  }
  return weightsLoaded(progress) ? t("ui.learn.phase.loading") : `${t("ui.learn.phase.download")}: ${megabytesText(progress)}`;
}

/**
 * Compare a version with the current one when they can be compared, else with the newest other one of the same kind.
 * @param {Object} s - the state of the tab.
 * @param {number} number - the version.
 */
function compareWith(s, number) {
  const cards = s.ctx.info().models;
  const other = partnerOf(cards, number, suggestingNow(s.ctx));
  if (other !== null) {
    s.compare.setPair(other, number);
    s.compare.element.classList.add("is-pinned");  // tall enough for the title to reach the top of the view on a short page
    s.compare.element.scrollIntoView({ block: "start" });  // its title at the top of the view, not at the bottom edge
  }
}

/**
 * Open the card of a version.
 * @param {Object} s - the state of the tab.
 * @param {number} number - the version.
 */
function openVersion(s, number) {
  s.opened = number;
  paint(s);
}

/**
 * Read what was done with the suggestions of each round (accepted without edit) and draw the card again.
 * @param {Object} s - the state of the tab.
 * @returns {Promise<void>} resolves when the rounds were read (what was shown stays if they cannot be).
 */
async function readRounds(s) {
  try {
    const answer = await api(`${s.ctx.base}/review/rounds`, { quiet: true });
    s.rounds = new Map(answer.rounds.map((item) => [item.model, item]));
    paint(s);
  } catch (error) {
    /* the line is optional */
  }
}

/**
 * Read the notes of the versions and draw again.
 * @param {Object} s - the state of the tab.
 * @returns {Promise<void>} resolves when drawn.
 */
async function refreshNotes(s) {
  s.notes = await readNotes(s.ctx.project.id);
  paint(s);
}

/**
 * Open the dialog of the note of a version and draw the note kept.
 * @param {Object} s - the state of the tab.
 * @param {number} number - the version.
 */
function askNote(s, number) {
  editNote(s.ctx.base, number, s.notes.get(number), (note) => {
    if (note) {
      s.notes.set(number, note);
    } else {
      s.notes.delete(number);
    }
    paint(s);
  });
}

/**
 * Build the row of a version in the table.
 * @param {Object} s - the state of the tab.
 * @param {Object} card - the version.
 * @param {number|null} current - the current version.
 * @param {boolean} named - name the metric in the cell (the header names one metric for every row otherwise).
 * @returns {HTMLElement} the row.
 */
function versionRow(s, card, current, named) {
  const { ctx } = s;
  const runLink = card.run?.job ? el("button", { type: "button", class: "btn btn-link run-back", text: t("ui.models.versions.run", { number: card.run.seq ?? "–" }), onclick: () => ctx.openRun(card.run.job) }) : null;
  const open = el("button", { type: "button", class: "btn btn-link", "aria-current": card.number === s.opened ? "true" : null, text: `m${card.number}`, onclick: () => openVersion(s, card.number) });
  const note = s.notes.has(card.number) ? el("span", { class: "version-row-note muted", text: s.notes.get(card.number) }) : null;
  const make = card.number === current ? el("span", { class: "badge badge-brand" }, icon("check"), el("span", { text: t("ui.models.versions.current") })) : null;
  // the row opens its card on a click outside its buttons; the name button (with aria-current) is the one of the keyboard
  return el("tr", { class: card.number === s.opened ? "is-open" : null, onclick: (event) => event.target.closest("button, a") === null && openVersion(s, card.number) }, el("td", {}, open, runLink, note, card.stale ? el("span", { class: "badge badge-warn", title: t("ui.models.versions.stale_regions_help"), text: t("ui.models.versions.stale_regions") }) : null), el("td", { title: versionName(card, ctx.families), text: versionName(card, ctx.families) }), el("td", { class: "num", "data-label": t("ui.models.versions.col_examples"), text: t("ui.models.runs.images", { n: formatNumber(card.support?.n ?? 0) }) }), el("td", { class: "hide-narrow", text: formatDate(card.created) }), el("td", { "data-label": t("ui.models.versions.card_measure"), title: referenceCell(card, named), text: referenceCell(card, named, true) }), el("td", {}, make));
}

/**
 * Build the table of the versions.
 * @param {Object} s - the state of the tab.
 * @param {Object[]} cards - the versions.
 * @param {number|null} current - the current version.
 * @returns {HTMLElement} the table.
 */
function versionTable(s, cards, current) {
  const type = s.ctx.project.type;
  const boxes = isObjectType(type);
  const shapes = SHAPE_TYPES.has(type);
  const head = ["ui.models.versions.col_version", "ui.models.versions.col_family", "ui.models.versions.col_examples", "ui.models.versions.col_created", shapes ? "ui.models.versions.col_reference_masks" : boxes ? "ui.models.runs.col_measure_map" : isAnomalyCard({ type }) ? "ui.models.versions.col_reference_anomaly" : cards.some((card) => card.measure?.multi_label) ? "ui.models.versions.col_reference_multi" : "ui.models.runs.col_measure", "ui.models.versions.col_current"];
  const narrow = new Set([3]);
  // a header names the metric of every row, unless versions of one and of several classes per image are mixed
  const multi = cards.filter((card) => card.measure?.multi_label).length;
  const named = multi > 0 && multi < cards.length;
  const rows = cards.map((card) => versionRow(s, card, current, named));
  return el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.versions.caption") }), el("thead", {}, el("tr", {}, ...head.map((key, index) => el("th", { scope: "col", class: `${narrow.has(index) ? "hide-narrow" : ""}${index === 2 ? " num" : ""}`.trim(), title: key === "ui.models.runs.col_measure" ? t("ui.models.macro_help") : null }, t(key))))), el("tbody", {}, ...rows));
}

/**
 * Give the current version: the one that suggests, the pinned one else the newest (`suggesting` of the list).
 * @param {Object} ctx - what the page knows (`info`, `current`).
 * @returns {number|null} its number, or null while no version suggests.
 */
function suggestingNow(ctx) {
  return ctx.info().suggesting ?? ctx.current();
}

/**
 * Say which version is the current one, the one that suggests, and why.
 * @param {number|null} pinned - the version pinned as current, or null.
 * @param {number|null} current - the version that suggests, or null.
 * @returns {string} the sentence of the banner.
 */
function bannerText(pinned, current) {
  if (pinned !== null) {
    return t("ui.models.versions.current_is", { model: pinned });
  }
  return current === null ? t("ui.models.versions.none_current") : t("ui.models.versions.newest_is", { model: current });
}

/**
 * Say in a few words that another version measures clearly better than the current one, and point to Evaluate, which
 * says it in full with the numbers and what to do.
 * @param {Array<Object>} cards - the versions.
 * @param {number|null} current - the version that suggests.
 * @param {string} projectId - the project.
 * @returns {Array<string|HTMLElement>} the sentence and the link, or nothing when no version does.
 */
function betterNote(cards, current, projectId) {
  const better = betterVersion(cards, current);
  return better ? [" ", t("ui.models.better", { better: better.number, model: current }), " ", el("a", { href: projectHref(projectId, "evaluate"), text: t("ui.next.result.evaluate") })] : [];
}

/**
 * Draw the table, the card of the version opened and the line about the current version.
 * @param {Object} s - the state of the tab.
 */
function paint(s) {
  const { ctx } = s;
  const cards = ctx.info().models;
  const pinned = ctx.current();
  const current = suggestingNow(ctx);
  s.empty.hidden = cards.length > 0;
  s.table.hidden = cards.length === 0;
  s.detail.hidden = cards.length === 0;
  s.banner.hidden = cards.length === 0;
  s.intro.hidden = cards.length === 0;
  if (cards.length === 0) {
    return;
  }
  s.banner.replaceChildren(bannerText(pinned, current), ...betterNote(cards, current, ctx.project.id));
  s.opened = cards.some((card) => card.number === s.opened) ? s.opened : (current ?? Math.max(...cards.map((card) => card.number)));
  s.table.replaceChildren(versionTable(s, cards, current));
  const card = cards.find((item) => item.number === s.opened);
  const drawn = drawVersionCard(card, { families: ctx.families, classes: ctx.project.classes, isCurrent: card.number === current, pinned: pinned !== null, canCompare: cards.length >= 2, view: s.view, actions: s.actions, predicting: card.number === current ? s.predicting : null, review: s.rounds.get(card.number) ?? null, suggesting: ctx.info().suggesting });
  drawn.querySelector(".run-head").after(noteLine(card.number, s.notes.get(card.number), () => askNote(s, card.number)));
  s.detail.replaceChildren(drawn);
}

/**
 * Draw everything again after the versions changed.
 * @param {Object} s - the state of the tab.
 */
function repaint(s) {
  paint(s);
  s.compare.repaint();
  readRounds(s);
  refreshNotes(s);
  s.weights.refresh();
  s.unknown?.refresh();
}
