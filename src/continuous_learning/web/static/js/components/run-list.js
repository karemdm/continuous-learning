/**
 * Models > Runs: the trainings of the type, newest first, in a table, and the card of the one picked (the newest
 * one at first). It follows the runs feed, so a training that runs moves its row and its chart while it is open.
 * @module components/run-list
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { bestEpoch, localized } from "../shell/families.js";
import { formatDate, formatDecimal } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { drawRunDetail, stateBadge } from "./run-detail.js";

/**
 * Find the best validation macro-F1 of a run.
 * @param {Object} run - the run.
 * @returns {string} the number, or an en dash when no epoch ended.
 */
export function bestF1(run) {
  const best = bestEpoch(run.history);
  const row = (run.history ?? []).find((item) => item.epoch === best);
  return row ? formatDecimal(row.val_macro_f1, 3) : "–";
}

/**
 * Create the Runs tab.
 * @param {Object} ctx - what the page knows (`families`, `feed`, `signal`, `openModel`).
 * @returns {{element: HTMLElement, repaint: Function}} the tab and a function that draws it again.
 */
export function createRunList(ctx) {
  const { feed } = ctx;
  let selected = null;
  let stopping = null;
  const view = { open: false };
  const empty = el("section", { class: "empty" }, el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("sparkle")), el("h2", { text: t("ui.models.runs.empty_title") }), el("p", { text: t("ui.models.runs.empty_text") }), el("button", { type: "button", class: "btn btn-secondary", text: t("ui.models.runs.empty_button"), onclick: () => ctx.openTrain() }));
  const table = el("div", { class: "table-frame runs-table" });
  const detail = el("div", { class: "runs-detail" });
  const element = el("div", { class: "runs" }, empty, table, detail);

  /**
   * Ask a running training to stop.
   * @param {string} job - the job id.
   */
  async function cancel(job) {
    stopping = job;
    paint();
    try {
      await api(`/api/jobs/${job}/cancel`, { method: "POST", quiet: true });
    } catch (error) {
      /* it may have ended already; the next reading shows it */
    }
  }

  /**
   * Draw the table and the card of the picked run.
   */
  function paint() {
    const runs = feed.runs();
    empty.hidden = runs.length > 0;
    table.hidden = runs.length === 0;
    detail.hidden = runs.length === 0;
    if (runs.length === 0) {
      return;
    }
    const current = runs.find((run) => run.job === selected) ?? runs[0];
    selected = current.job;
    const rows = runs.map((run, index) => {
      const name = t("ui.models.runs.name", { number: runs.length - index });
      const family = ctx.families.find((item) => item.id === run.family);
      const open = el("button", { type: "button", class: "btn btn-link", "aria-current": run.job === selected ? "true" : null, title: run.job, text: name, onclick: () => {
        selected = run.job;
        paint();
      } });
      return el("tr", { "aria-selected": run.job === selected ? "true" : "false" }, el("td", {}, open), el("td", { text: `${localized(family?.name) || run.family} · ${family?.variants.find((item) => item.id === run.variant)?.label ?? run.variant}` }), el("td", { class: "hide-narrow", text: run.device }), el("td", {}, stateBadge(run.state)), el("td", { class: "num", text: String(run.history?.length ?? 0) }), el("td", { class: "num", text: bestF1(run) }), el("td", { class: "hide-narrow", text: formatDate(run.started) }), el("td", { class: "hide-narrow", text: run.model ? `m${run.model}` : "–" }));
    });
    const head = ["ui.models.runs.col_run", "ui.models.runs.col_family", "ui.models.runs.col_device", "ui.models.runs.col_state", "ui.models.runs.col_epochs", "ui.models.runs.col_macro", "ui.models.runs.col_started", "ui.models.runs.col_version"];
    const narrow = new Set([2, 6, 7]);
    table.replaceChildren(el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.runs.caption") }), el("thead", {}, el("tr", {}, ...head.map((key, index) => el("th", { scope: "col", class: `${narrow.has(index) ? "hide-narrow" : ""}${index === 4 || index === 5 ? " num" : ""}`.trim(), text: t(key) })))), el("tbody", {}, ...rows)));
    const family = ctx.families.find((item) => item.id === current.family);
    const card = current.model ? ctx.info().models.find((item) => item.number === current.model) ?? null : null;
    detail.replaceChildren(drawRunDetail(current, { family, now: Date.now(), view, stopping: stopping === current.job && current.state === "running", onCancel: () => cancel(current.job), onOpenModel: ctx.openVersion, hasModel: ctx.hasVersion, card }));
  }

  feed.subscribe(paint);
  paint();
  return { element, repaint: paint };
}
