/**
 * Models > Versions: the table of the versions of the type (family and size, examples, when it was made, the
 * reference macro-F1 with its interval and n, and which one is current), the card of the one
 * opened, and the comparison of two. Making a version current always asks first and is never done by itself.
 * @module components/version-list
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDate, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { SHAPE_TYPES, isObjectType } from "../shell/types.js";
import { createComparePanel } from "./compare-panel.js";
import { createMenu } from "./menu.js";
import { createUnknownPanel } from "./unknown-panel.js";
import { confirmMakeCurrent, deleteVersionDialog, makeCurrent, openModelExport, predictCurrent } from "./version-actions.js";
import { drawVersionCard, isAnomalyCard, isFinetuned, isShapeCard, referenceCell, versionName } from "./version-card.js";

/**
 * Create the Versions tab.
 * @param {Object} ctx - what the page knows (`project`, `base`, `signal`, `families`, `info`, `current`, `reload`,
 *   `openTrain`).
 * @returns {{element: HTMLElement, repaint: Function}} the tab and a function that draws it again.
 */
export function createVersionList(ctx) {
  let opened = null;
  let predicting = null;
  let rounds = new Map();
  const view = { open: false };
  const empty = el("section", { class: "empty" }, el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("queue")), el("h2", { text: t("ui.models.versions.empty_title") }), el("p", { text: t("ui.models.versions.empty_text") }), el("button", { type: "button", class: "btn btn-secondary", text: t("ui.models.runs.empty_button"), onclick: () => ctx.openTrain() }));
  const banner = el("p", { class: "versions-line", hidden: true });
  const table = el("div", { class: "table-frame versions-table" });
  const detail = el("div", { class: "runs-detail" });
  const compare = createComparePanel(ctx);
  const unknown = isObjectType(ctx.project.type) ? null : createUnknownPanel({ project: ctx.project });
  const element = el("div", { class: "runs" }, empty, banner, table, detail, ...(SHAPE_TYPES.has(ctx.project.type) ? [] : [compare.element]), ...(unknown ? [unknown.element] : []));

  /**
   * Ask, then make a version current.
   * @param {number} number - the version.
   * @returns {Promise<void>} resolves when it is done or was not confirmed.
   */
  async function ask(number) {
    const card = ctx.info().models.find((item) => item.number === number);
    const confirmed = await confirmMakeCurrent({ number, current: ctx.current(), answers: card?.suggested !== undefined });
    if (confirmed) {
      await makeCurrent(ctx, number);
    }
  }

  /**
   * Run the current fine-tuned version again.
   * @param {number} number - the version.
   * @returns {Promise<void>} resolves when the job ended.
   */
  async function predict(number) {
    predicting = { busy: true, text: t("ui.models.predict.working") };
    paint();
    await predictCurrent(ctx, number, (job) => {
      const total = job.progress?.total ?? 0;
      predicting = { busy: true, text: total > 0 ? t("ui.models.predict.progress", { done: formatNumber(job.progress.done), total: formatNumber(total) }) : t("ui.models.predict.working") };
      paint();
    });
    predicting = null;
    paint();
  }

  const actions = {
    makeCurrent: ask,
    predict,
    export: (number) => openModelExport(ctx, number),
    openRun: (job) => ctx.openRun(job),
    remove: (number) => deleteVersionDialog(ctx, number),
    compare: (number) => {
      const cards = ctx.info().models;
      const other = cards.find((card) => card.number === ctx.current() && card.number !== number) ?? cards.find((card) => card.number !== number);
      if (other) {
        compare.setPair(other.number, number);
        compare.element.classList.add("is-pinned");  // tall enough for the title to reach the top of the view on a short page
        compare.element.scrollIntoView({ block: "start" });  // its title at the top of the view, not at the bottom edge
      }
    },
  };

  /**
   * Read what was done with the suggestions of each round (accepted without edit) and draw the card again.
   * @returns {Promise<void>} resolves when the rounds were read (what was shown stays if they cannot be).
   */
  async function readRounds() {
    try {
      const answer = await api(`${ctx.base}/review/rounds`, { quiet: true });
      rounds = new Map(answer.rounds.map((item) => [item.model, item]));
      paint();
    } catch (error) {
      /* the line is optional */
    }
  }

  /**
   * Draw the table, the card of the version opened and the line about the current version.
   */
  function paint() {
    const cards = ctx.info().models;
    const current = ctx.current();
    empty.hidden = cards.length > 0;
    table.hidden = cards.length === 0;
    detail.hidden = cards.length === 0;
    banner.hidden = cards.length === 0;
    if (cards.length === 0) {
      return;
    }
    banner.textContent = current === null ? t("ui.models.versions.none_current") : t("ui.models.versions.current_is", { model: current });
    opened = cards.some((card) => card.number === opened) ? opened : (current ?? Math.max(...cards.map((card) => card.number)));
    const boxes = isObjectType(ctx.project.type);
    const shapes = SHAPE_TYPES.has(ctx.project.type);
    const rows = cards.map((card) => {
      const runLink = card.run?.job ? el("button", { type: "button", class: "btn btn-link run-back", text: t("ui.models.versions.run", { number: card.run.seq ?? "–" }), onclick: () => ctx.openRun(card.run.job) }) : null;
      const open = el("button", { type: "button", class: "btn btn-link", "aria-current": card.number === opened ? "true" : null, text: `m${card.number}`, onclick: () => {
        opened = card.number;
        paint();
      } });
      const make = card.number === current ? el("span", { class: "badge badge-brand" }, icon("check"), el("span", { text: t("ui.models.versions.current") })) : null;
      const items = [{ label: t("ui.models.delete.button"), icon: "trash", danger: true, onSelect: () => actions.remove(card.number) }];
      if (card.number !== current) {
        items.unshift({ label: t("ui.models.versions.make_current"), icon: "check", onSelect: () => ask(card.number) });
      }
      return el("tr", { "aria-selected": card.number === opened ? "true" : "false" }, el("td", {}, open, runLink, card.stale ? el("span", { class: "badge badge-warn", title: t("ui.models.versions.stale_regions_help"), text: t("ui.models.versions.stale_regions") }) : null), el("td", { title: versionName(card, ctx.families), text: versionName(card, ctx.families) }), el("td", { class: "num", "data-label": t(boxes ? "ui.models.versions.col_images" : "ui.models.versions.col_examples"), text: formatNumber(card.support?.n ?? 0) }), el("td", { class: "hide-narrow", text: formatDate(card.created) }), el("td", { "data-label": t("ui.models.versions.card_measure"), title: referenceCell(card), text: referenceCell(card) }), el("td", {}, make), el("td", { class: "row-menu" }, createMenu({ label: t("ui.models.versions.actions", { model: card.number }), items })));
    });
    const head = ["ui.models.versions.col_version", "ui.models.versions.col_family", boxes ? "ui.models.versions.col_images" : "ui.models.versions.col_examples", "ui.models.versions.col_created", shapes ? "ui.models.versions.col_reference_masks" : boxes ? "ui.models.versions.col_reference_boxes" : isAnomalyCard({ type: ctx.project.type }) ? "ui.models.versions.col_reference_anomaly" : "ui.models.versions.col_reference", "ui.models.versions.col_current", "ui.models.versions.col_actions"];
    const narrow = new Set([3]);
    table.replaceChildren(el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.versions.caption") }), el("thead", {}, el("tr", {}, ...head.map((key, index) => el("th", { scope: "col", class: `${narrow.has(index) ? "hide-narrow" : ""}${index === 2 ? " num" : ""}`.trim() }, index === head.length - 1 ? el("span", { class: "sr-only", text: t(key) }) : t(key))))), el("tbody", {}, ...rows)));
    const card = cards.find((item) => item.number === opened);
    detail.replaceChildren(drawVersionCard(card, { families: ctx.families, classes: ctx.project.classes, isCurrent: card.number === current, canCompare: cards.length >= 2, view, actions, predicting: (isFinetuned(card) || isShapeCard(card)) && card.number === current ? predicting : null, review: rounds.get(card.number) ?? null }));
  }

  /**
   * Draw everything again after the versions changed.
   */
  function repaint() {
    paint();
    compare.repaint();
    readRounds();
    unknown?.refresh();
  }

  paint();
  readRounds();
  return {
    element,
    repaint,
    open: (number) => {
      opened = number;
      paint();
    },
  };
}
