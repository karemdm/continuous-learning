/**
 * Models > Runs: the history of every learning of the type, newest first. A learning from examples and a training
 * are rows of the same table (run, family and size, examples, reference measure, state, version, started; the origin
 * is in the card of the run), so a short learning and a long training are compared by the same columns; the card
 * of the selected run changes (the per-epoch chart only when the run has a history). Cancelled and failed runs stay
 * in the list with the reason in words. A run is named by its number (`seq`), which never changes; a run rebuilt from
 * an old version carries a "Rebuilt" chip. Nothing here makes a version current, sets a threshold or promotes.
 * On a phone the table becomes a list of cards that open in place.
 * @module components/run-list
 */

import { headName } from "./learn-panel.js";
import { api, codeText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { bestEpoch, localized } from "../shell/families.js";
import { formatDate, formatDay, formatDecimal, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { isBoxMeasure, measureStatus } from "../shell/measure.js";
import { drawCurves, metricOf } from "./run-chart.js";
import { boxSteps, isBoxRun, paramRows, restartedNote, splitNote, stateBadge, tile, warningNotes } from "./run-detail.js";
import { examplesList } from "./train-panel.js";

/** How many runs a page reads. */
const PAGE = 50;
/** The columns of the table, their text and the widths at which they are hidden. */
/**
 * Say where a run started from: its setting "Learn again on its own" for a run that began on its own.
 * @param {Object} run - a run of the feed.
 * @returns {string} the text of the column.
 */
function originText(run) {
  return run.origin === "auto" ? t("ui.learn.auto.title") : t(`ui.models.runs.origin.${run.origin ?? "train"}`);
}

const COLUMNS = [
  ["run", "ui.models.runs.col_run", ""],
  ["family", "ui.models.runs.col_family", ""],
  ["examples", "ui.models.runs.col_examples", "hide-medium"],
  ["measure", "ui.models.runs.col_measure", "num"],
  ["state", "ui.models.runs.col_state", ""],
  ["version", "ui.models.runs.col_version", ""],
  ["started", "ui.models.runs.col_started", "hide-medium"],
];

/**
 * Tell whether a run has a reference measure with a value (the column shows only while some run has one).
 * @param {Object} run - a run (`state`, `model`, `measure`).
 * @returns {boolean} true when the measure of its version was made.
 */
export function isMeasured(run) {
  return run.state === "done" && Boolean(run.model) && measureStatus(run.measure) === "measured" && Boolean(primaryOf(run.measure).estimate);
}

/**
 * Give the name of a run: its number, which never changes.
 * @param {Object} run - a run (`seq`).
 * @returns {string} for example "Run 14".
 */
export function runName(run) {
  return t("ui.models.runs.name", { number: run.seq ?? "–" });
}

/**
 * Pick the primary number of a measure: macro-F1, mAP50 for a version of boxes, mask mAP50 or mIoU for polygons and
 * masks (the version says which in `output`), or the image AUROC of the anomaly type.
 * @param {Object|null} measure - the measure of the version of a run.
 * @param {Array<string>} [produces] - what the family of the run answers with (`region_probs`, `instance_masks`...):
 *   it names the measure of a run that has none yet.
 * @returns {{estimate: Object|null, n: number, key: string}} the value with its interval, its n (images) and the key
 *   of its name.
 */
export function primaryOf(measure, produces = []) {
  const output = measure?.output ?? ["region_probs", "instance_masks"].find((name) => produces.includes(name));
  if (output === "region_probs") {
    return { estimate: measure?.miou ?? null, n: measure?.n?.images ?? 0, key: "ui.evaluate.region.miou" };
  }
  if (isBoxMeasure(measure)) {
    return { estimate: measure.map50 ?? null, n: measure.n?.images ?? 0, key: output === "instance_masks" ? "ui.evaluate.mask.map" : "ui.evaluate.box.map" };
  }
  if (measure?.auroc) {
    return { estimate: measure.auroc, n: measure.n ?? 0, key: "ui.models.compare.auroc" };
  }
  if (output === "instance_masks") {
    return { estimate: null, n: 0, key: "ui.evaluate.mask.map" };
  }
  return { estimate: measure?.macro_f1 ?? null, n: measure?.n ?? 0, key: "ui.evaluate.macro" };
}

/**
 * Pick the footnote that says what the measure column is: macro-F1, mAP50 or the image AUROC of the anomaly type.
 * @param {Array<Object>} runs - the runs of the list.
 * @returns {string} the key of the text.
 */
export function measureNoteKey(runs) {
  if (runs.some((run) => run.measure?.output === "region_probs")) {
    return "ui.models.runs.measure_note_miou";
  }
  if (runs.some((run) => isBoxMeasure(run.measure))) {
    return "ui.models.runs.measure_note_map";
  }
  return runs.some((run) => run.measure?.auroc) ? "ui.models.runs.measure_note_auroc" : "ui.models.runs.measure_note";
}

/**
 * Make the cell of the reference measure: the value, or a muted dash that says why there is none in its tooltip.
 * @param {Object} run - a run.
 * @returns {HTMLElement} the `td`.
 */
function measureTd(run) {
  const text = measureCell(run);
  if (text === t("ui.models.runs.not_measured")) {
    return el("td", { class: "num muted", title: t("ui.models.runs.not_measured_why"), text: "–" });
  }
  return el("td", { class: "num", text });
}

/**
 * Write the reference measure of a run for a cell: value, 95% interval and n, or why there is none.
 * @param {Object} run - a run (`measure`, `state`).
 * @returns {string} "0.82 (0.74–0.89) · n 240", "Not enough data", "Not measured" or "–" without a version.
 */
export function measureCell(run) {
  if (run.state !== "done" || !run.model) {
    return "–";
  }
  const status = measureStatus(run.measure);
  if (status === "not_enough_data") {
    return t("ui.models.runs.not_enough");
  }
  const primary = primaryOf(run.measure);
  if (status !== "measured" || !primary.estimate) {
    return t("ui.models.runs.not_measured");
  }
  const { value, low, high } = primary.estimate;
  return t("ui.models.runs.measure_cell", { value: formatDecimal(value), low: formatDecimal(low), high: formatDecimal(high), n: formatNumber(primary.n) });
}

/**
 * Write the examples a run learned from: images, and boxes for a type of boxes.
 * @param {Object} run - a run (`support`).
 * @returns {string} "320 images" or "320 images · 1,840 boxes", "–" when unknown.
 */
export function examplesCell(run) {
  const support = run.support ?? {};
  if (typeof support.images !== "number") {
    return "–";
  }
  if (typeof support.boxes === "number") {
    return t("ui.models.runs.images_boxes", { n: formatNumber(support.images), boxes: formatNumber(support.boxes) });
  }
  return t("ui.models.runs.images", { n: formatNumber(support.images) });
}

/**
 * Give the row a key moves the selection to.
 * @param {number} count - the rows.
 * @param {number} at - the row selected.
 * @param {string} key - the key pressed.
 * @returns {number|null} the row, or null for a key that does not move.
 */
export function moveSelection(count, at, key) {
  if (count === 0) {
    return null;
  }
  const target = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: count - 1 }[key];
  return target === undefined ? null : Math.min(count - 1, Math.max(0, target));
}

/**
 * Say why a run did not make a version, in words.
 * @param {Object} run - a run (`state`, `error`).
 * @returns {string} the sentence, or "" for a run that is running or done.
 */
export function runReason(run) {
  if (run.state === "cancelled") {
    return t("ui.models.runs.cancelled_note");
  }
  if (run.state !== "failed") {
    return "";
  }
  return run.error === "interrupted" ? t("ui.models.runs.interrupted") : t("ui.models.runs.failed", { reason: codeText(run.error ?? "unknown", {}) });
}

/**
 * Merge the first page (kept fresh by the feed) with the older pages read with "Show more".
 * @param {Array<Object>} first - the runs of the first page.
 * @param {Array<Object>} older - the runs read after it.
 * @returns {Array<Object>} the runs, newest first, each once.
 */
export function mergeRuns(first, older) {
  const seen = new Set(first.map((run) => run.job));
  return [...first, ...older.filter((run) => !seen.has(run.job))];
}

/**
 * Create the Runs tab.
 * @param {Object} ctx - what the page knows (`base`, `project`, `families`, `feed`, `info`, `openVersion`,
 *   `hasVersion`, `openTrain`, `signal`).
 * @returns {{element: HTMLElement, repaint: Function, open: Function}} the tab, a function that draws it again and
 *   `open(job)`, which selects a run and moves the focus to its card (the deep link `?run=<job>`).
 */
export function createRunList(ctx) {
  const { feed } = ctx;
  let selected = null;
  let stopping = null;
  let older = [];
  let failure = null;
  let readAt = null;
  let loaded = false;
  const states = new Map();
  const view = { open: false };
  const empty = el("section", { class: "empty" }, el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("sparkle")), el("h2", { text: t("ui.models.runs.empty_title") }), el("p", { text: t("ui.models.runs.empty_text") }), el("button", { type: "button", class: "btn btn-secondary", text: t("ui.models.runs.empty_button"), onclick: () => ctx.openTrain() }));
  const banner = el("div", { class: "notice notice-warn run-history-error", hidden: true });
  const table = el("div", { class: "table-frame run-history-table" });
  const cards = el("ul", { class: "run-history-cards", "aria-label": t("ui.models.runs.caption") });
  const paging = el("div", { class: "run-history-paging" });
  const detail = el("div", { class: "run-history-detail" });
  const live = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  const list = el("div", { class: "run-history-list" }, table, cards, paging);
  const element = el("div", { class: "run-history" }, banner, empty, el("div", { class: "run-history-body" }, list, detail), live);
  element.querySelector(".run-history-body").setAttribute("aria-busy", "true");
  list.prepend(skeleton());

  /**
   * Give the placeholder rows shown before the first reading.
   * @returns {HTMLElement} six grey rows.
   */
  function skeleton() {
    return el("div", { class: "run-history-skeleton", "aria-hidden": "true" }, ...Array.from({ length: 6 }, () => el("span", { class: "skeleton skeleton-line" })));
  }

  /**
   * Ask a running learning to stop.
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
   * Read the next page of older runs.
   */
  async function more() {
    const runs = mergeRuns(feed.runs(), older);
    const last = runs[runs.length - 1];
    try {
      const page = await api(`${ctx.base}/runs?limit=${PAGE}&before=${last.seq}`, { quiet: true });
      const before = runs.length;
      older = [...older, ...page.runs];
      paint();
      table.querySelectorAll("tbody .run-name")[before]?.focus();
    } catch (error) {
      failure = error;
      paint();
    }
  }

  /**
   * Draw the version cell of a run: a link to it, its name when it was deleted, or a dash.
   * @param {Object} run - the run.
   * @returns {HTMLElement} the cell content.
   */
  function versionCell(run) {
    if (!run.model) {
      return el("span", { text: "–" });
    }
    if (run.model_exists === false || !ctx.hasVersion(run.model)) {
      return el("span", { text: t("ui.models.run.version_deleted", { model: run.model }) });
    }
    return el("button", { type: "button", class: "btn btn-link", text: `m${run.model}`, onclick: () => ctx.openVersion(run.model) });
  }

  /**
   * Make the name button of a run (the one tab stop of its row).
   * @param {Object} run - the run.
   * @param {number} index - its row.
   * @param {Array<Object>} runs - every run shown.
   * @returns {HTMLElement} the button.
   */
  function nameButton(run, index, runs) {
    const button = el("button", { type: "button", class: "btn btn-link run-name", "aria-current": run.job === selected ? "true" : null, tabindex: run.job === selected ? "0" : "-1", text: runName(run), onclick: () => select(run.job) });
    button.addEventListener("keydown", (event) => {
      const target = moveSelection(runs.length, index, event.key);
      if (target !== null) {
        event.preventDefault();
        select(runs[target].job);
        table.querySelectorAll("tbody .run-name")[target]?.focus();
      }
    });
    return button;
  }

  /**
   * Draw the card of the selected run.
   * @param {Object} run - the run.
   * @returns {HTMLElement} the card.
   */
  function drawCard(run) {
    const family = ctx.families.find((item) => item.id === run.family);
    const card = run.model ? ctx.info().models.find((item) => item.number === run.model) ?? null : null;
    const name = `${localized(family?.name) || run.family} · ${family?.variants.find((item) => item.id === run.variant)?.label ?? run.variant ?? ""}`;
    const heading = el("h3", { tabindex: "-1", class: "run-card-title", text: runName(run) });
    const open = run.model && run.model_exists !== false && ctx.hasVersion(run.model) ? el("button", { type: "button", class: "btn btn-primary btn-sm", onclick: () => ctx.openVersion(run.model) }, el("span", { text: t("ui.models.run.open_version", { model: run.model }) })) : null;
    const cancelButton = run.state === "running" ? el("button", { type: "button", class: "btn btn-secondary btn-sm", disabled: stopping === run.job, onclick: () => cancel(run.job) }, icon("stop"), el("span", { text: stopping === run.job ? t("ui.models.run.stopping") : t("ui.models.run.cancel") })) : null;
    const head = el("div", { class: "run-head" }, el("div", { class: "run-title" }, heading, stateBadge(run.state), run.origin === "rebuilt" ? el("span", { class: "badge", text: t("ui.models.runs.rebuilt_chip") }) : null), el("div", { class: "card-actions" }, open, cancelButton));
    const meta = el("p", { class: "muted", text: `${name} · ${run.origin === "rebuilt" ? formatDate(run.finished).split(",")[0] : formatDate(run.started)}` });
    const reason = runReason(run);
    const steps = run.state === "running" && isBoxRun(run) ? el("ol", { class: "box-steps", "aria-label": t("ui.models.boxrun.steps") }, ...boxSteps(run).map((item) => el("li", { class: `box-step box-step-${item.state}`, "aria-current": item.state === "current" ? "step" : null }, el("span", { text: t(`ui.models.boxrun.step.${item.step}`) })))) : null;
    const primary = primaryOf(run.measure, family?.produces ?? []);
    const tiles = el("div", { class: "metrics" }, tile(t(primary.key), primary.estimate ? formatDecimal(primary.estimate.value) : "–", run.model ? measureCell(run) : ""), tile(t("ui.models.runs.col_examples"), examplesCell(run)));
    const suggested = run.suggested;
    const levels = suggested ? el("p", { class: "muted", text: t("ui.models.runs.levels", { a: formatNumber(suggested.likely ?? 0), b: formatNumber(suggested.uncertain ?? 0), c: formatNumber(suggested.dont_know ?? 0) }) }) : null;
    const rows = [[t("ui.models.runs.col_origin"), originText(run)]];
    if (card?.head?.head) {
      rows.push([t("ui.models.card.head"), headName(card)]);
    }
    if (card?.extractor?.component) {
      rows.push([t("ui.models.runs.backbone"), [card.extractor.component, card.extractor.variant, card.extractor.size ? `${card.extractor.size} px` : ""].filter(Boolean).join(" · ")]);
    }
    if (suggested) {
      rows.push([t("ui.models.runs.written"), formatNumber(suggested.boxes ?? suggested.n ?? 0)]);
    }
    if (run.split?.train !== undefined && run.kind === "finetune") {
      rows.push([t("ui.models.run.examples"), t("ui.models.run.split", { train: run.split.train, validation: run.split.validation })]);
    }
    const facts = el("dl", { class: "facts" }, ...rows.flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: value })]));
    const perClass = card?.support?.per_class ? el("div", { class: "side-block" }, el("h4", { class: "side-label", text: t("ui.models.train.examples") }), examplesList(ctx.project.classes, card.support.per_class)) : null;
    const chart = (run.history?.length ?? 0) > 0 ? drawCurves(run, bestEpoch(run.history, metricOf(run.history, run.type).key), view) : null;
    const params = paramRows(run, family);
    const used = run.kind === "finetune" && params.length > 0 ? el("details", { class: "run-params" }, el("summary", { text: t("ui.models.run.params") }), el("dl", { class: "facts" }, ...params.flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: value })]))) : null;
    return el("section", { class: "run-card", "aria-label": runName(run) }, head, meta, ...restartedNote(run), reason ? el("p", { class: run.state === "failed" ? "field-error" : "muted", text: reason }) : null, steps, tiles, levels, ...(run.kind === "finetune" ? splitNote(run.split) : []), ...warningNotes(run.warned), chart, perClass, facts, used);
  }

  /**
   * Select a run: mark its row and draw its card.
   * @param {string} job - the run.
   */
  function select(job) {
    selected = job;
    paint();
  }

  /**
   * Draw the table, the phone cards, the paging and the card of the selected run.
   */
  function paint() {
    if (!loaded) {
      return;
    }
    const runs = mergeRuns(feed.runs(), older);
    const body = element.querySelector(".run-history-body");
    list.querySelector(".run-history-skeleton")?.remove();
    body.removeAttribute("aria-busy");
    failure = feed.error?.() ?? failure;
    banner.hidden = failure === null;
    if (failure) {
      const said = feed.runs().length > 0 && readAt ? `${t("ui.models.runs.read_failed")} ${t("ui.models.runs.read_at", { time: readAt })}` : t("ui.models.runs.read_failed");
      banner.replaceChildren(el("p", { role: "alert" }, icon("warning"), el("span", { text: said })), el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.models.runs.retry"), onclick: () => {
        failure = null;
        feed.refresh();
      } }));
    }
    empty.hidden = runs.length > 0 || failure !== null;
    body.hidden = runs.length === 0;
    if (runs.length === 0) {
      return;
    }
    for (const run of runs) {
      const before = states.get(run.job);
      if (before !== undefined && before !== run.state) {
        live.textContent = t("ui.models.runs.live", { number: run.seq ?? "", state: t(`ui.models.state.${run.state}`), model: run.model ?? "–" });
      }
      states.set(run.job, run.state);
    }
    const current = runs.find((run) => run.job === selected) ?? runs[0];
    selected = current.job;
    const showMeasure = runs.some(isMeasured);
    const measureColumn = runs.some((run) => run.measure?.output === "region_probs") ? "ui.models.runs.col_measure_miou" : runs.some((run) => isBoxMeasure(run.measure)) ? "ui.models.runs.col_measure_map" : null;
    const columns = COLUMNS.filter(([key]) => key !== "measure" || showMeasure).map(([key, label, cls]) => [key, key === "measure" && measureColumn ? measureColumn : label, cls]);
    const rows = runs.map((run, index) => {
      const family = ctx.families.find((item) => item.id === run.family);
      const familyText = `${localized(family?.name) || run.family} · ${family?.variants.find((item) => item.id === run.variant)?.label ?? run.variant ?? ""}`;
      const cells = {
        run: el("td", {}, nameButton(run, index, runs), run.origin === "rebuilt" ? el("span", { class: "badge run-rebuilt", title: t("ui.models.runs.rebuilt_chip"), text: t("ui.models.runs.origin.rebuilt") }) : null),
        family: el("td", { class: "run-col-family", title: familyText, text: familyText }),
        examples: el("td", { class: "hide-medium", text: examplesCell(run) }),
        measure: measureTd(run),
        state: el("td", { class: "run-col-nowrap" }, stateBadge(run.state)),
        version: el("td", { class: "run-col-nowrap" }, versionCell(run)),
        started: el("td", { class: "hide-medium run-col-nowrap", text: formatDay(run.origin === "rebuilt" ? run.finished : run.started) }),
      };
      return el("tr", { "aria-selected": run.job === selected ? "true" : "false" }, ...columns.map(([key]) => cells[key]));
    });
    table.replaceChildren(el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.runs.caption") }), el("thead", {}, el("tr", {}, ...columns.map(([, key, cls]) => el("th", { scope: "col", class: cls || null, text: t(key) })))), el("tbody", {}, ...rows)));
    cards.replaceChildren(...runs.map((run) => {
      const open = run.job === selected;
      const family = ctx.families.find((item) => item.id === run.family);
      const toggle = el("button", { type: "button", class: "run-history-card", "aria-expanded": String(open), onclick: () => select(open ? null : run.job) }, el("span", { class: "run-history-card-line" }, el("strong", { text: runName(run) }), stateBadge(run.state)), el("span", { class: "muted", text: localized(family?.name) || run.family }), el("span", { text: measureCell(run) }), el("span", { class: "muted", text: `${run.model ? `m${run.model} · ` : ""}${formatDate(run.started)}` }));
      return el("li", {}, ...[toggle, open ? drawCard(run) : null].filter(Boolean));
    }));
    const total = feed.total?.() ?? runs.length;
    const showing = el("p", { class: "muted", text: t("ui.models.runs.showing", { shown: formatNumber(runs.length), total: formatNumber(total) }) });
    paging.replaceChildren(...[showing, showMeasure ? el("p", { class: "muted", text: t(measureNoteKey(runs)) }) : null, runs.length < total ? el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.models.runs.more", { n: PAGE }), onclick: more }) : null].filter(Boolean));
    detail.replaceChildren(drawCard(current));
  }

  feed.subscribe(() => {
    loaded = true;
    if (!feed.error?.()) {
      readAt = new Date().toLocaleTimeString();
    }
    paint();
  });
  return {
    element,
    repaint: () => {
      loaded = true;
      paint();
    },
    open: (job) => {
      selected = job;
      paint();
      detail.querySelector(".run-card-title")?.focus();
      table.querySelector('tr[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
    },
  };
}
