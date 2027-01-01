/**
 * Models > Runs: the history of every learning of the type, newest first. A learning from examples and a training
 * are rows of the same table (run, family and size, examples, reference measure, state, version, started; the origin
 * is in the card of the run), so a short learning and a long training are compared by the same columns; the card
 * of the selected run changes (the per-epoch chart only when the run has a history). Paused, canceled and failed runs
 * stay in the list with the reason in words; a paused one has Resume, which goes on from what it kept. A
 * learning that waits in the queue is on top, without a number yet, and can be removed from the queue there. A run is named by its number (`seq`), which never changes; a run rebuilt from
 * an old version carries a "Rebuilt" chip. Nothing here makes a version current, sets a threshold or promotes.
 * On a phone the table becomes a list of cards that open in place.
 * @module components/run-list
 */

import { headName } from "./learn-texts.js";
import { api } from "../shell/api.js";
import { resumeJob } from "../shell/poll.js";
import { el, reducedMotion } from "../shell/dom.js";
import { bestEpoch, findVariant, localized, nameWithSize } from "../shell/families.js";
import { formatDate, formatDay, formatDecimal, formatNumber, formatTime } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { suggestionsLine } from "../shell/measure.js";
import { pauseJob, shownState, stateBadge } from "../shell/activity.js";
import { examplesCell, isMeasured, measureCell, measureNote, measureNoteKey, measureTd, pendingNote, primaryOf, runName, runReason } from "./run-cells.js";
import { drawCurves, metricOf } from "./run-chart.js";
import { boxProgress, boxSteps, isBoxRun, paramRows, ranFor, restartedNote, splitNote, tile, warningNotes } from "./run-detail.js";
import { examplesList } from "./example-chips.js";
import { measureTile } from "./measure-tile.js";
import { askCancelLearning, clearDeletedButton, deleteRunButton, deleteStoppedButton, isStopped, versionGone } from "./run-clear.js";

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
 * Give the placeholder rows shown before the first reading.
 * @returns {HTMLElement} six grey rows.
 */
function skeleton() {
  return el("div", { class: "run-history-skeleton", "aria-hidden": "true" }, ...Array.from({ length: 6 }, () => el("span", { class: "skeleton skeleton-line" })));
}

/**
 * Name the family and size of a run.
 * @param {Object} ctx - what the page knows (`families`).
 * @param {Object} run - the run.
 * @returns {string} for example "DINOv2 · Small".
 */
function familyText(ctx, run) {
  const family = ctx.families.find((item) => item.id === run.family);
  return nameWithSize(localized(family?.name) || run.family, findVariant(family, run.variant)?.label ?? run.variant ?? "");
}

/**
 * Build the state of the tab: what the page knows, the runs read, the selection and the elements.
 * @param {Object} ctx - what the page knows (see `createRunList`).
 * @returns {Object} the state.
 */
function createState(ctx) {
  const s = { ctx, feed: ctx.feed, selected: null, older: [], failure: null, readAt: null, loaded: false, states: new Map(), view: { open: false } };
  s.empty = el("section", { class: "empty", hidden: true }, el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("sparkle")), el("h2", { text: t("ui.models.runs.empty_title") }), el("p", { text: t("ui.models.runs.empty_text") }), el("button", { type: "button", class: "btn btn-primary", text: t("ui.models.runs.empty_button"), onclick: () => ctx.openTrain() }));
  s.banner = el("div", { class: "notice notice-warn run-history-error", hidden: true });
  s.table = el("div", { class: "table-frame run-history-table" });
  s.cards = el("ul", { class: "run-history-cards", "aria-label": t("ui.models.runs.caption") });
  s.paging = el("div", { class: "run-history-paging" });
  s.detail = el("div", { class: "run-history-detail" });
  s.live = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  // one line says what a run is, apart from the version it makes
  s.intro = el("p", { class: "versions-line", text: t("ui.models.runs.intro") });
  s.list = el("div", { class: "run-history-list" }, s.intro, s.table, s.cards, s.paging);
  s.body = el("div", { class: "run-history-body", "aria-busy": "true" }, s.list, s.detail);
  s.element = el("div", { class: "run-history" }, s.banner, s.empty, s.body, s.live);
  s.list.prepend(skeleton());
  return s;
}

/**
 * Pause a running learning, or take a queued one out of the queue (at once; it leaves no run). The list is read
 * again: a running one then says Stopping (`cancel_requested`) until it ends Paused.
 * @param {Object} s - the state of the tab.
 * @param {Object} run - the run (`job`, `state`).
 */
async function pause(s, run) {
  await pauseJob({ ...run, id: run.job });
  await s.feed.refresh();
}

/**
 * Put a paused learning back in the queue, so it goes on from what it kept, and read the list again; a refusal
 * (the same work already runs...) shows as a toast.
 * @param {Object} s - the state of the tab.
 * @param {string} job - the job id.
 */
async function resume(s, job) {
  await resumeJob(job).catch(() => null);
  await s.feed.refresh();
}

/**
 * Read the next page of older runs.
 * @param {Object} s - the state of the tab.
 */
async function more(s) {
  const runs = mergeRuns(s.feed.runs(), s.older);
  const last = runs[runs.length - 1];
  try {
    const page = await api(`${s.ctx.base}/runs?limit=${PAGE}&before=${last.seq}`, { quiet: true });
    const before = runs.length;
    s.older = [...s.older, ...page.runs];
    paint(s);
    s.table.querySelectorAll("tbody .run-name")[before]?.focus();
  } catch (error) {
    s.failure = error;
    paint(s);
  }
}

/**
 * Draw the version cell of a run: a link to it, its name when it was deleted, or a dash.
 * @param {Object} ctx - what the page knows.
 * @param {Object} run - the run.
 * @returns {HTMLElement} the cell content.
 */
function versionCell(ctx, run) {
  if (!run.model) {
    return el("span", { text: "–" });
  }
  if (run.model_exists === false || !ctx.hasVersion(run.model)) {
    return el("span", { text: t("ui.models.run.version_deleted", { model: run.model }) });
  }
  return el("button", { type: "button", class: "btn btn-link", text: `m${run.model}`, onclick: () => ctx.openVersion(run.model) });
}

/**
 * Move the selection with the arrows, Home and End on the name of a run.
 * @param {Object} s - the state of the tab.
 * @param {Array<Object>} runs - every run shown.
 * @param {number} index - the row of the name.
 * @param {KeyboardEvent} event - the key.
 */
function onNameKey(s, runs, index, event) {
  const target = moveSelection(runs.length, index, event.key);
  if (target !== null) {
    event.preventDefault();
    select(s, runs[target].job);
    s.table.querySelectorAll("tbody .run-name")[target]?.focus();
  }
}

/**
 * Make the name button of a run (the one tab stop of its row): it opens the card of the run, scrolled into view with
 * the focus on its title, also when the run was already selected.
 * @param {Object} s - the state of the tab.
 * @param {Object} run - the run.
 * @param {number} index - its row.
 * @param {Array<Object>} runs - every run shown.
 * @returns {HTMLElement} the button.
 */
function nameButton(s, run, index, runs) {
  const button = el("button", { type: "button", class: "btn btn-link run-name", "aria-current": run.job === s.selected ? "true" : null, tabindex: run.job === s.selected ? "0" : "-1", text: runName(run), onclick: () => showCard(s, run.job) });
  button.addEventListener("keydown", (event) => onNameKey(s, runs, index, event));
  return button;
}

/**
 * Name the network a run used in words: the label of its size in the catalogue (the ids only when it is not there).
 * @param {{component: string, variant?: string, size?: number}} extractor - the network recorded in the card.
 * @param {Object|undefined} family - the family of the run.
 * @returns {string} for example "ViT-S/14 · 224 px".
 */
function backboneText(extractor, family) {
  const key = `${extractor.component}:${extractor.variant}`;
  const found = family?.variants?.find((item) => item.component_variant === key || item.id === extractor.variant);
  const name = found?.label ?? [extractor.component, extractor.variant].filter(Boolean).join(" ");
  return [name, extractor.size ? `${extractor.size} px` : ""].filter(Boolean).join(" · ");
}

/**
 * Say how a fine-tune split its examples, for the note of the Examples tile.
 * @param {Object} run - the run.
 * @param {Object|undefined} family - the family of the run (a run by example trains nothing: no validation examples).
 * @returns {string} for example "15 images teach the model, 3 are validation examples", or "" for any other run.
 */
function splitText(run, family) {
  const trained = run.split?.train !== undefined && run.kind === "finetune" && family?.approach === "finetune";
  return trained ? t("ui.models.run.split", { train: run.split.train, validation: run.split.validation }) : "";
}

/**
 * Write the facts of a run: its origin, the head and the backbone (the suggestions have their line, the split is the
 * note of the Examples tile).
 * @param {Object} run - the run.
 * @param {Object|null} card - the card of its version, when it has one.
 * @param {Object|undefined} family - the family of the run.
 * @returns {Array<Array<string>>} the rows, `[label, value]`.
 */
function factRows(run, card, family) {
  const rows = [[t("ui.models.runs.col_origin"), originText(run)]];
  if (ranFor(run)) {
    rows.push([t("ui.models.run.duration"), ranFor(run)]);
  }
  if (card?.head?.head) {
    rows.push([t("ui.models.card.head"), headName(card)]);
  }
  if (card?.extractor?.component) {
    rows.push([t("ui.models.runs.backbone"), backboneText(card.extractor, family)]);
  }
  return rows;
}

/**
 * Draw the head of the card of a run: its name, state and chip, Open version, Pause (Remove from queue for a
 * learning that has not started), Cancel for a running one (it stops and its run is deleted), Resume for a
 * paused one, and Delete for a paused, canceled or failed run.
 * @param {Object} s - the state of the tab.
 * @param {Object} run - the run.
 * @returns {HTMLElement} the head.
 */
function cardHead(s, run) {
  const { ctx } = s;
  const heading = el("h2", { tabindex: "-1", class: "run-card-title", text: runName(run) });
  const open = run.model && run.model_exists !== false && ctx.hasVersion(run.model) ? el("button", { type: "button", class: "btn btn-primary btn-sm", onclick: () => ctx.openVersion(run.model) }, el("span", { text: t("ui.models.run.open_version", { model: run.model }) })) : null;
  const stopping = run.cancel_requested === true;
  const words = run.state === "queued" ? "ui.models.run.remove_queue" : stopping ? "ui.models.run.pausing" : "ui.models.run.pause";
  const help = run.state === "running" && Number(run.epochs ?? 0) > 0 ? t("ui.activity.pause_epochs") : undefined;  // the epoch under way is not kept
  const pauseButton = ["running", "queued"].includes(run.state) ? el("button", { type: "button", class: "btn btn-secondary btn-sm", disabled: stopping, title: help, onclick: () => pause(s, run) }, icon(run.state === "queued" ? "stop" : "pause"), el("span", { text: t(words) })) : null;
  const cancelButton = run.state === "running" ? el("button", { type: "button", class: "btn btn-secondary btn-sm", disabled: stopping, title: t("ui.models.run.cancel_help"), onclick: () => askCancelLearning(ctx.base, run.job, () => removed(s, (item) => item.job === run.job)) }, icon("close"), el("span", { text: t("ui.models.run.cancel") })) : null;
  const resumeButton = run.resumable ? el("button", { type: "button", class: "btn btn-primary btn-sm", onclick: () => resume(s, run.job) }, el("span", { text: t("ui.activity.resume") })) : null;
  const remove = deleteRunButton(ctx.base, run, runName(run), () => removed(s, (item) => item.job === run.job));
  return el("div", { class: "run-head" }, el("div", { class: "run-title" }, heading, stateBadge(shownState(run)), run.origin === "rebuilt" ? el("span", { class: "badge", text: t("ui.models.runs.rebuilt_chip") }) : null), el("div", { class: "card-actions" }, open, pauseButton, cancelButton, resumeButton, remove));
}

/**
 * Make the tile of the reference measure of a run: the tile of Evaluate and Versions once its version is measured with
 * an interval, else the value (or "–") with why there is no interval yet.
 * @param {Object} run - the run.
 * @param {{estimate: Object|null, key: string, plain: boolean, n: number}} primary - its main measure (`primaryOf`).
 * @returns {HTMLElement} the tile.
 */
function measuredTile(run, primary) {
  const { estimate } = primary;
  if (run.model && run.model_exists !== false && !primary.plain && typeof estimate?.low === "number" && isMeasured(run)) {
    return measureTile(t(primary.key), estimate, t("ui.models.measure.images_n", { n: formatNumber(primary.n) }), { key: run.measure?.primary ?? "" });
  }
  return tile(t(primary.key), estimate ? formatDecimal(estimate.value) : "–", run.model ? measureNote(run) : pendingNote(run, primary));
}

/**
 * Draw the card of the selected run.
 * @param {Object} s - the state of the tab.
 * @param {Object} run - the run.
 * @returns {HTMLElement} the card.
 */
function drawCard(s, run) {
  const { ctx } = s;
  if (run.state === "queued") {
    const meta = el("p", { class: "muted", text: `${familyText(ctx, run)} · ${formatDate(run.queued)}` });
    return el("section", { class: "run-card", "aria-label": runName(run) }, cardHead(s, run), meta, el("p", { class: "muted", text: t("ui.models.runs.queued_note") }));
  }
  const family = ctx.families.find((item) => item.id === run.family);
  const card = run.model ? ctx.info().models.find((item) => item.number === run.model) ?? null : null;
  const meta = el("p", { class: "muted", text: `${familyText(ctx, run)} · ${run.origin === "rebuilt" ? formatDate(run.finished).split(",")[0] : formatDate(run.started)}` });
  const reason = runReason(run);
  const steps = run.state === "running" && isBoxRun(run, family) ? el("ol", { class: "box-steps", "aria-label": t("ui.models.boxrun.steps") }, ...boxSteps(run).map((item) => el("li", { class: `box-step box-step-${item.state}`, "aria-current": item.state === "current" ? "step" : null }, el("span", { text: t(`ui.models.boxrun.step.${item.step}`) })))) : null;
  const progress = steps ? boxProgress(run) : "";
  const counted = progress ? el("p", { class: "muted box-run-progress", role: "status", text: progress }) : null;
  const primary = primaryOf(run.measure, family?.produces ?? []);
  const measured = reason ? null : measuredTile(run, primary);  // a run that made no version has nothing to measure
  const tiles = el("div", { class: "metrics" }, measured, tile(t("ui.models.runs.col_examples"), examplesCell(run), splitText(run, family)));
  const line = suggestionsLine(run.suggested);
  const levels = line ? el("p", { class: "muted", text: line }) : null;
  const facts = el("dl", { class: "facts" }, ...factRows(run, card, family).flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: value })]));
  const perClass = card?.support?.per_class ? el("div", { class: "side-block" }, el("h3", { class: "side-label", text: t("ui.models.runs.per_class") }), examplesList(ctx.project.classes, card.support.per_class)) : null;
  const chart = (run.history?.length ?? 0) > 0 ? drawCurves(run, bestEpoch(run.history, metricOf(run.history, run.type).key), s.view) : null;
  const params = paramRows(run, family);
  const used = run.kind === "finetune" && params.length > 0 ? el("details", { class: "run-params" }, el("summary", { text: t("ui.models.run.params") }), el("dl", { class: "facts" }, ...params.flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: value })]))) : null;
  return el("section", { class: "run-card", "aria-label": runName(run) }, cardHead(s, run), meta, ...restartedNote(run), reason ? el("p", { class: run.state === "failed" ? "field-error" : "muted", text: reason }) : null, steps, counted, tiles, levels, ...(run.kind === "finetune" && family?.approach === "finetune" ? splitNote(run.split) : []), ...warningNotes(run.warned), chart, perClass, facts, used);
}

/**
 * Select a run: mark its row and draw its card.
 * @param {Object} s - the state of the tab.
 * @param {string|null} job - the run.
 */
function select(s, job) {
  s.selected = job;
  paint(s);
}

/**
 * Read the runs again (Retry of the banner).
 * @param {Object} s - the state of the tab.
 */
function retry(s) {
  s.failure = null;
  s.feed.refresh();
}

/**
 * Draw the banner of a failed reading, with the time of the last good one when runs are shown.
 * @param {Object} s - the state of the tab.
 */
function paintBanner(s) {
  s.banner.hidden = s.failure === null;
  if (s.failure) {
    const said = s.feed.runs().length > 0 && s.readAt ? `${t("ui.models.runs.read_failed")} ${t("ui.models.runs.read_at", { time: s.readAt })}` : t("ui.models.runs.read_failed");
    s.banner.replaceChildren(el("p", { role: "alert" }, icon("warning"), el("span", { text: said })), el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.models.runs.retry"), onclick: () => retry(s) }));
  }
}

/**
 * Announce the runs whose state changed since the last drawing.
 * @param {Object} s - the state of the tab.
 * @param {Array<Object>} runs - the runs.
 */
function announce(s, runs) {
  for (const run of runs) {
    const before = s.states.get(run.job);
    if (before !== undefined && before !== shownState(run)) {
      s.live.textContent = t(run.model ? "ui.models.runs.live" : "ui.models.runs.live_no_version", { number: run.seq ?? "", state: t(`ui.models.state.${shownState(run)}`), model: run.model });
    }
    s.states.set(run.job, shownState(run));
  }
}

/**
 * Make the row of a run in the table.
 * @param {Object} s - the state of the tab.
 * @param {Array<Array<string>>} columns - the columns shown.
 * @param {Array<Object>} runs - every run shown.
 * @param {Object} run - the run.
 * @param {number} index - its row.
 * @returns {HTMLElement} the row.
 */
function tableRow(s, columns, runs, run, index) {
  const text = familyText(s.ctx, run);
  const cells = {
    run: el("td", {}, nameButton(s, run, index, runs), run.origin === "rebuilt" ? el("span", { class: "badge run-rebuilt", title: t("ui.models.runs.rebuilt_chip"), text: t("ui.models.runs.origin.rebuilt") }) : null),
    family: el("td", { class: "run-col-family", title: text, text }),
    examples: el("td", { class: "hide-medium", text: examplesCell(run) }),
    measure: measureTd(run),
    state: el("td", { class: "run-col-nowrap" }, stateBadge(shownState(run))),
    version: el("td", { class: "run-col-nowrap" }, versionCell(s.ctx, run)),
    started: el("td", { class: "hide-medium run-col-nowrap", text: formatDay(run.origin === "rebuilt" ? run.finished : run.started ?? run.queued) }),
  };
  // the row opens its card on a click outside its buttons; the name button (with aria-current) is the one of the keyboard
  return el("tr", { class: run.job === s.selected ? "is-open" : null, onclick: (event) => event.target.closest("button, a") === null && showCard(s, run.job) }, ...columns.map(([key]) => cells[key]));
}

/**
 * Draw the table of the runs (the measure column only while some run has a measure).
 * @param {Object} s - the state of the tab.
 * @param {Array<Object>} runs - the runs.
 * @param {boolean} showMeasure - some run has a measure.
 */
function paintTable(s, runs, showMeasure) {
  const measureColumn = { "ui.models.runs.measure_note_miou": "ui.models.runs.col_measure_miou", "ui.models.runs.measure_note_map": "ui.models.runs.col_measure_map" }[measureNoteKey(runs)] ?? null;
  const columns = COLUMNS.filter(([key]) => key !== "measure" || showMeasure).map(([key, label, cls]) => [key, key === "measure" && measureColumn ? measureColumn : label, cls]);
  const rows = runs.map((run, index) => tableRow(s, columns, runs, run, index));
  s.table.replaceChildren(el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.runs.caption") }), el("thead", {}, el("tr", {}, ...columns.map(([, key, cls]) => el("th", { scope: "col", class: cls || null, text: t(key) })))), el("tbody", {}, ...rows)));
}

/**
 * Make the phone card of a run, open in place when it is the one selected.
 * @param {Object} s - the state of the tab.
 * @param {Object} run - the run.
 * @returns {HTMLElement} the list item.
 */
function phoneCard(s, run) {
  const open = run.job === s.selected;
  const toggle = el("button", { type: "button", class: "run-history-card", "aria-expanded": String(open), onclick: () => select(s, open ? null : run.job) }, el("span", { class: "run-history-card-line" }, el("strong", { text: runName(run) }), stateBadge(shownState(run))), el("span", { class: "muted", text: familyText(s.ctx, run) }), el("span", { text: measureCell(run) }), el("span", { class: "muted", text: `${run.model ? `m${run.model} · ` : ""}${formatDate(run.started ?? run.queued)}` }));
  return el("li", {}, ...[toggle, open ? drawCard(s, run) : null].filter(Boolean));
}

/**
 * Draw the table, the phone cards, the paging and the card of the selected run.
 * @param {Object} s - the state of the tab.
 */
function paint(s) {
  if (!s.loaded) {
    return;
  }
  const { feed, body } = s;
  const runs = mergeRuns(feed.runs(), s.older);
  s.list.querySelector(".run-history-skeleton")?.remove();
  body.removeAttribute("aria-busy");
  s.failure = feed.error?.() ?? s.failure;
  paintBanner(s);
  s.empty.hidden = runs.length > 0 || s.failure !== null;
  body.hidden = runs.length === 0;
  if (runs.length === 0) {
    return;
  }
  announce(s, runs);
  const current = runs.find((run) => run.job === s.selected) ?? runs[0];
  s.selected = current.job;
  const showMeasure = runs.some(isMeasured);
  paintTable(s, runs, showMeasure);
  s.cards.replaceChildren(...runs.map((run) => phoneCard(s, run)));
  const total = feed.total?.() ?? runs.length;
  const showing = el("p", { class: "muted", text: t("ui.models.runs.showing", { shown: formatNumber(runs.length), total: formatNumber(total) }) });
  s.paging.replaceChildren(...[showing, showMeasure ? el("p", { class: "muted", text: t(measureNoteKey(runs)) }) : null, runs.length < total ? el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.models.runs.more", { n: PAGE }), onclick: () => more(s) }) : null, clearDeletedButton(s.ctx.base, runs, () => removed(s, versionGone)), deleteStoppedButton(s.ctx.base, runs, () => removed(s, isStopped))].filter(Boolean));
  s.detail.replaceChildren(drawCard(s, current));
}

/**
 * Read the runs again after some were removed (those of deleted versions, or cancelled and failed ones).
 * @param {Object} s - the state of the tab.
 * @param {Function} gone - tells whether a run read with "Show more" was removed.
 * @returns {Promise<void>} resolves when the list was read again.
 */
async function removed(s, gone) {
  s.older = s.older.filter((run) => !gone(run));
  await s.feed.refresh();
}

/**
 * Draw the runs the feed read, noting the time of a good reading.
 * @param {Object} s - the state of the tab.
 */
function onFeed(s) {
  s.loaded = true;
  if (!s.feed.error?.()) {
    s.readAt = formatTime();
  }
  paint(s);
}

/**
 * Draw the tab again, now that the page read it once.
 * @param {Object} s - the state of the tab.
 */
function repaint(s) {
  s.loaded = true;
  paint(s);
}

/**
 * Select a run and show its card (the name of the run is clicked): the focus goes to its title, and a card that starts
 * in the lower half of the screen is scrolled to the top, so its facts are seen.
 * @param {Object} s - the state of the tab.
 * @param {string} job - the run.
 */
function showCard(s, job) {
  select(s, job);
  const title = s.detail.querySelector(".run-card-title");
  if (!title) {
    return;
  }
  title.focus({ preventScroll: true });
  if (title.getBoundingClientRect().top > window.innerHeight / 2) {
    title.scrollIntoView({ block: "start", behavior: reducedMotion() ? "auto" : "smooth" });
  }
}

/**
 * Select a run and move the focus to its card (the deep link `?run=<job>`).
 * @param {Object} s - the state of the tab.
 * @param {string} job - the run.
 */
function open(s, job) {
  select(s, job);
  s.detail.querySelector(".run-card-title")?.focus();
  s.table.querySelector('tr.is-open')?.scrollIntoView({ block: "nearest" });
}

/**
 * Create the Runs tab.
 * @param {Object} ctx - what the page knows (`base`, `project`, `families`, `feed`, `info`, `openVersion`,
 *   `hasVersion`, `openTrain`, `signal`).
 * @returns {{element: HTMLElement, repaint: Function, open: Function}} the tab, a function that draws it again and
 *   `open(job)`, which selects a run and moves the focus to its card (the deep link `?run=<job>`).
 */
export function createRunList(ctx) {
  const s = createState(ctx);
  s.feed.subscribe(() => onFeed(s));
  return { element: s.element, repaint: () => repaint(s), open: (job) => open(s, job) };
}
