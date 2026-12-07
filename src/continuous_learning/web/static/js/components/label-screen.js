/**
 * The Label screen of one project, a workspace that fits the window: the header strip (title, project and the
 * progress in one line), then the collapsible queue, the stage (tool rail, the image with all the free space,
 * previous / next / zoom / undo) and the right panel with its tabs (Classes, Info). The page does not scroll
 * on a computer; each panel scrolls inside itself. On a phone the image gets about half of the height with the
 * classes under it.
 *
 * One class per image. The person clicks a class, presses its number (1 to 9), types part of its name, or picks
 * one of the recent classes; the label is saved at once and the next image opens (unless auto-advance is off).
 * Above the work area the review filter splits the images in scope into To label, Suggestions to review and
 * Labeled; in "Suggestions to review" (Uncertain first) Accept (Enter, A), another class (a digit or the picker)
 * and Reject (X) take the image out of the list at once and open the next one, with Undo on a toast (U, Ctrl+Z).
 * Images kept to measure are left out unless the person includes them; their suggestion is then drawn only after
 * "Show suggestion", so a blind label stays possible.
 * Everything the person does is drawn immediately and confirmed by the API in the background; an old `rev`
 * (another tab labelled the image first) opens a dialog that says what is there and offers "keep" or "use mine".
 * The markup comes from `<template id="view-label">`; this module fills and drives it.
 * @module components/label-screen
 */

import { ApiError, api, canRetry, errorText } from "../shell/api.js";
import { sectionHref, setCurrentProject } from "../shell/current-project.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatDate, formatNumber } from "../shell/format.js";
import { historyLines } from "./label-history.js";
import { registerScopedHotkeys } from "../shell/hotkeys.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { ALL, classIdsFromRoute, keepClassesInRoute, takeRequestedReview, withClassIds } from "../shell/image-filter.js";
import { pushRecent, readRecent } from "../shell/recent-classes.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { anchorToasts, showToast } from "../shell/toast.js";
import { ANOMALY, typePath } from "../shell/types.js";
import { createClassPicker } from "./class-picker.js";
import { createFilterBar } from "./filter-bar.js";
import { createAnomalyMap } from "./anomaly-map.js";
import { createAnomalyRegion } from "./anomaly-region.js";
import { createImageTune } from "./image-tune.js";
import { createLabelCanvas } from "./label-canvas.js";
import { createLabelInfo } from "./label-info.js";
import { createSuggestionOutline, createSuggestions } from "./label-suggestion.js";
import { createLearnPanel } from "./learn-panel.js";
import { DONT_KNOW, levelText, personChip, rejectedNote, suggestionChip } from "./provenance-chip.js";
import { createProvenanceLegend } from "./provenance-legend.js";
import { SEGMENTS, createReviewFilter } from "./review-filter.js";
import { createLabelProgress } from "./label-progress.js";
import { createLabelQueue } from "./label-queue.js";
import { emptyList } from "./review-empty.js";
import { createScopeStrip, formatScope, parseScope, readProjectSummary, readScopeSummary, scopeExists } from "./label-scope.js";
import { createLabelSession } from "./label-session.js";
import { createLabelTabs } from "./label-tabs.js";
import { WHOLE, createScopeBar, scopeQuery } from "./scope-bar.js";
import { TOOLS, createToolRail } from "./label-tools.js";

const AUTO_KEY = "label_auto_advance";
/** The order of To label and Suggestions to review, remembered per project and type (`label_order.<id>.<type>`). */
const ORDER_KEY = "label_order";
const QUEUE_KEY = "label_queue";
const TAB_KEY = "label_tab";
/** From this width the queue is open the first time (a narrower window keeps the room for the image). */
const QUEUE_OPEN_FROM = "(min-width: 1600px)";
const SUMMARY_DELAY_MS = 400;
const PRELOAD_AHEAD = 2;
const DIGIT = /^(Digit|Numpad)([1-9])$/;

/**
 * Tell whether a key press is a letter (the start of a class name typed without opening the search first).
 * @param {KeyboardEvent} event - the key press.
 * @returns {boolean} true for a single letter, with or without Shift.
 */
function isLetter(event) {
  return event.key.length === 1 && /^\p{L}$/u.test(event.key);
}

/**
 * Tell whether a key press is the accept key (A). It stays the accept key while the suggestion is still loading
 * or when there is none: it then does nothing, instead of starting a class search that the next Enter would
 * pick as a class the person never chose.
 * @param {KeyboardEvent} event - the key press.
 * @returns {boolean} true for A without Shift.
 */
export function isAcceptKey(event) {
  return event.code === "KeyA" && !event.shiftKey;
}

/**
 * Read the task (and its jobs) the screen is scoped to.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type (the jobs come with the labeled count of it).
 * @param {{task: number, job: number|null}} scope - what the address names.
 * @returns {Promise<{task: Object, jobs: number[]}>} the task and the job numbers of it.
 * @throws {ApiError} when the task does not exist, or the job is not one of its jobs (`task_job_not_found`).
 */
export async function readScope(projectId, type, scope) {
  const route = `/api/projects/${projectId}/tasks/${scope.task}`;
  const task = await api(`${route}?type=${encodeURIComponent(type)}`, { quiet: true });
  const listing = await api(`${route}/jobs?type=${encodeURIComponent(type)}`, { quiet: true });
  if (scope.job !== null && !listing.jobs.some((job) => job.n === scope.job)) {
    throw new ApiError(404, "task_job_not_found", { job: scope.job, jobs: listing.jobs.length }, "");
  }
  return { task, jobs: listing.jobs.map((job) => job.n) };
}

/**
 * Mount the Label screen.
 * @param {HTMLElement} root - the page (the cloned `view-label` template).
 * @param {{id: string, name: string, type: string, classes: Array<{id: string, name: string, color: string}>}} project - the
 *   project, with the annotation type worked on and its classes (see `withTypes`).
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @param {{task: number, job: number|null}|null} [scope] - label only the images of this task or job (null: the whole project).
 * @returns {Promise<void>} resolves when the first image is shown (or the empty state).
 */
export async function mountLabel(root, project, signal, scope = null) {
  const q = (selector) => root.querySelector(selector);
  const classes = project.classes;
  const byId = new Map(classes.map((item) => [item.id, item]));
  const base = typePath(project.id, project.type);
  const queueScope = { type: project.type, ...(scope ? scopeQuery(scope) : {}) };
  const scopeMemory = `label_scope_${project.id}`;  // "project", "<task>" or "<task>/<job>": where Label opens next time
  let scopeInfo = null;
  let tasks = [];
  try {
    tasks = (await api(`/api/projects/${project.id}/tasks?type=${encodeURIComponent(project.type)}`, { quiet: true })).tasks;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
  if (scope === null) {
    const saved = parseScope(readSetting(scopeMemory));
    if (saved !== null && (await scopeExists(project.id, project.type, saved, tasks))) {
      window.location.replace(sectionHref("label", saved.task, saved.job));  // the router draws the page again on it
      return;
    }
  } else {
    writeSetting(scopeMemory, formatScope(scope));
  }
  if (signal.aborted) {
    return;
  }
  q("#label-loading").hidden = true;

  /**
   * Show a sentence and a link instead of the screen (no classes yet, no images yet).
   * @param {string} textKey - the text.
   * @param {string} linkKey - the text of the link.
   * @param {string} href - where the link goes.
   */
  function showEmpty(textKey, linkKey, href) {
    q("#label-empty-text").textContent = t(textKey);
    q("#label-empty-link").textContent = t(linkKey);
    q("#label-empty-link").setAttribute("href", href);
    q("#label-empty").hidden = false;
  }

  /**
   * Read the numbers the screen works on: those of the job (or task) it is scoped to, else of the whole project.
   * @returns {Promise<Object>} `{total_images, labeled, unlabeled, per_class}`.
   */
  function readSummary() {
    return scope ? readScopeSummary(project.id, project.type, scope) : readProjectSummary(base);
  }

  let summary;
  try {
    if (scope) {
      scopeInfo = await readScope(project.id, project.type, scope);
    }
    summary = await readSummary();
  } catch (error) {
    q("#label-error-text").textContent = error instanceof ApiError ? errorText(error) : String(error);
    q("#label-error").hidden = false;
    return;
  }
  if (signal.aborted) {
    return;
  }
  if (classes.length === 0) {
    showEmpty("ui.label.no_classes", "ui.label.go_project", sectionHref("settings"));
    return;
  }
  if (summary.total_images === 0) {
    showEmpty("ui.label.no_images", "ui.label.go_data", sectionHref("data"));
    return;
  }

  const asked = takeRequestedReview(project.id);  // "Review these in Label" of Data, or an Overview count
  let includeHeld = Boolean(asked?.includeReference);
  const orderKey = `${ORDER_KEY}.${project.id}.${project.type}`;
  let order = readSetting(orderKey, "default") === "useful" ? "useful" : "default";
  let classIds = classIdsFromRoute(window.location.hash, classes);  // `?class=c001,c004`: the same view as in Data
  let hasModel = true;
  /** What the last answers took out of the review list, to put back on undo: image id -> {image, index, suggestion}. */
  const answered = new Map();
  /** Images kept to measure whose suggestion the person asked to see. */
  const revealed = new Set();

  /**
   * Read the three buckets of the scope and the suggestions per level (`suggestions` of the summary).
   * @returns {Promise<Object|null>} the counts, or null when they could not be read.
   */
  async function readReview() {
    const query = new URLSearchParams(scope ? scopeQuery(scope) : {});
    for (const id of classIds) {
      query.append("class_id", id);
    }
    try {
      return (await api(`${base}/labels/summary?${query}`, { quiet: true })).suggestions ?? null;
    } catch (error) {
      return null;
    }
  }

  /**
   * Build the filter of a segment of the review.
   * @param {"to_label"|"review"|"labeled"} segment - the segment.
   * @param {string|null} [level] - the level of "Suggestions to review", or null for all.
   * @returns {Object} the filter of the queue.
   */
  function segmentFilter(segment, level = null) {
    return { kind: segment, classIds, level, includeReference: includeHeld, order };
  }

  let review = await readReview();
  if (signal.aborted) {
    return;
  }
  /** The version whose suggestions the list on screen shows; a newer one is offered with Show, never swapped in. */
  let loadedModel = review?.model ?? null;
  let filter = asked
    ? segmentFilter(asked.segment, asked.level ?? null)
    : segmentFilter(review && review.to_label === 0 ? (review.to_review > 0 ? "review" : "labeled") : "to_label");
  keepClassesInRoute(filter, classes);
  let retryLast = null;
  let recent = readRecent(project.id);
  let summaryTimer = null;
  let endNote = false;  // true while the note on screen is the end of the list: it is written again when the counts change
  let autoAdvance = readSetting(AUTO_KEY, "on") !== "off";

  const progress = createLabelProgress({ classes, legend: false });
  q("#label-progress").append(progress.element);
  const filters = createFilterBar({
    projectId: project.id,
    type: project.type,
    classes,
    kinds: false,
    onChange: (next) => {
      filter = next;
      classIds = next.classIds ?? [];
      keepClassesInRoute(filter, classes);
      if (!SEGMENTS.includes(filter.kind)) {
        reviewFilter.set({ segment: null, level: null });
      }
      queue.reload(filter);
      refreshSummary();  // the counts of the segments are of the classes chosen
    },
  });
  filters.set(filter);
  q("#label-filters").append(filters.element);
  const reviewFilter = createReviewFilter({
    ordering: true,
    onLearn: () => learn.button.querySelector("button")?.focus(),
    onChange: applyReview,
    onShow: showNewer,
    onEverything: () => {
      filter = withClassIds(ALL, classIds);
      reviewFilter.set({ segment: null, level: null });
      filters.set(filter);
      queue.reload(filter);
    },
  });
  reviewFilter.set({ segment: filter.kind, level: filter.level ?? null, includeReference: includeHeld, order });
  reviewFilter.setCounts(review, loadedModel);
  q("#label-layout").before(reviewFilter.element);
  const heldStrip = el("div", { class: "held-strip", role: "note", hidden: true });
  q("#label-current").before(heldStrip);

  /**
   * Show the images of a segment of the review (the person changed the segment, the level or the toggle).
   * @param {{segment: string|null, level: string|null, includeReference: boolean, order: string}} state - the review
   *   filter.
   */
  function applyReview(state) {
    const held = state.includeReference !== includeHeld;
    includeHeld = state.includeReference;
    if (state.order !== order) {
      order = state.order;
      writeSetting(orderKey, order);
    }
    filter = state.segment === null ? withClassIds(ALL, classIds) : segmentFilter(state.segment, state.level);
    filters.set(filter);
    queue.reload(filter);
    if (held) {
      refreshSummary();
    }
  }

  /**
   * Change the review filter from the screen itself (an empty state, Shift+R) as if the person had.
   * @param {Object} next - what changes.
   */
  function chooseReview(next) {
    reviewFilter.set(next);
    applyReview(reviewFilter.state());
  }

  const session = createLabelSession({ projectId: project.id, type: project.type, onSave: paintSave, onSettled: scheduleSummary });
  const canvas = createLabelCanvas({ onZoom: paintZoom, onSwipe: (step) => queue.move(step) });
  q("#label-canvas").append(canvas.element);
  let queueOpen = (readSetting(QUEUE_KEY) ?? (window.matchMedia(QUEUE_OPEN_FROM).matches ? "open" : "closed")) === "open";
  // the tool rail: the queue button, the tools of the type, then the image adjustments
  const rail = createToolRail({
    items: [
      { id: "queue", icon: "queue", label: "ui.label.queue.show", caption: "ui.label.queue.caption", pressed: queueOpen, onClick: () => setQueueOpen(!queueOpen) },
      ...(TOOLS[project.type] ?? []).map((tool) => ({ ...tool, pressed: true })),
      ...(project.type === ANOMALY ? [{ id: "where", icon: "layers", label: "ui.anomaly.where.label", caption: "ui.anomaly.where.caption", onClick: () => where.toggle() }] : []),
      ...(project.type === ANOMALY ? [{ id: "region", icon: "segment", label: "ui.anomaly.region.label", caption: "ui.anomaly.region.caption", pressed: true, onClick: () => region.toggle() }] : []),
      { id: "tune", icon: "sliders", label: "ui.label.tune.open", caption: "ui.label.tune.caption", onClick: () => tune.toggle() },
    ],
  });
  q("#label-rail").append(rail.element);
  // "Show where" (anomaly only): the score map in the heatmap layer; off by default, remembered per project
  const where = project.type === ANOMALY
    ? createAnomalyMap({
      projectId: project.id,
      base,
      layer: canvas.layer("heatmap"),
      onChange: ({ on, reason }) => {
        rail.setPressed("where", on && reason === null);
        rail.setDisabled("where", reason !== null, reason === null ? "" : where.reasonText(reason));
      },
      onBlocked: (text) => showToast(text, { plain: true }),
    })
    : null;
  // "Defect region" (anomaly only): the mask that came with the image, shown over it; on by default
  const region = project.type === ANOMALY
    ? createAnomalyRegion({
      projectId: project.id,
      layer: canvas.layer("labels"),
      onChange: ({ on, available }) => {
        rail.setPressed("region", on && available);
        rail.setDisabled("region", !available, available ? "" : t("ui.anomaly.region.none"));
      },
      onBlocked: (text) => showToast(text, { plain: true }),
    })
    : null;
  if (where) {
    q("#label-work").append(where.legend);
  }
  const tune = createImageTune({
    projectId: project.id,
    onChange: (values) => {
      canvas.setTune(values);
      rail.setMarked("tune", values !== null);
    },
    onToggle: (open) => rail.setPressed("tune", open),
  });
  q("#label-work").append(tune.element, tune.badge);
  const queue = createLabelQueue({
    projectId: project.id,
    signal,
    classes,
    scope: queueScope,
    onSelect: showImage,
    onChange: paintQueue,
  });
  q("#label-queue").append(queue.element);
  const legend = createProvenanceLegend();
  q("#label-queue").append(legend.element);

  /**
   * Show the legend only when there is something to explain: a label of a person or a suggestion.
   */
  function paintLegend() {
    legend.element.hidden = !review || (review.to_review ?? 0) + (review.labeled ?? 0) === 0;
  }
  paintLegend();
  const info = createLabelInfo({ onForget: forget });
  const suggestions = createSuggestions({ projectId: project.id, type: project.type });
  const outline = createSuggestionOutline(canvas.element);
  /** The suggestion of the image on screen while nobody has labeled it (null otherwise). */
  let openSuggestion = null;
  const learn = createLearnPanel({
    projectId: project.id,
    type: project.type,
    fold: true,
    autoLearn: true,
    signal,
    onLearned: () => refreshSummary(),  // a new version is offered with Show (see `checkVersion`), never swapped in
    onState: (data) => {
      hasModel = data.models.length > 0;
      reviewFilter.setModel(hasModel);
    },
  });
  q("#label-learn").append(learn.button);
  q("#label-auto").append(learn.autoBar);  // fold + autoLearn always draw the bar
  q("#label-learn-card").append(learn.card);
  const tabs = createLabelTabs({
    tabs: [
      { id: "classes", label: "ui.label.classes", panel: q("#label-panel-classes") },
      { id: "info", label: "ui.label.tab.info", panel: info.element },
    ],
    initial: readSetting(TAB_KEY, "classes"),
    onChange: (id) => writeSetting(TAB_KEY, id),
  });
  q("#label-panel-info").remove();
  q("#label-tabs").append(tabs.element);
  const picker = createClassPicker({
    classes,
    counts: summary.per_class,
    recent,
    describe: describeClass,
    onPick: (item, how) => assign(item, how),
    onCreate: createClass,
  });
  q("#label-picker-host").append(picker.element);
  progress.update(summary);

  /**
   * Say what choosing a class does, for a screen reader and for the tooltip.
   * @param {{id: string, name: string}} item - the class.
   * @param {number} count - images with this class.
   * @param {number} place - its position in the project order.
   * @returns {string} for example "Label as Crack, 12 images, key 3".
   */
  function describeClass(item, count, place) {
    const label = queue?.current()?.label ?? null;
    const verb = label?.class_id === item.id ? "ui.label.class.current" : label ? "ui.label.class.replace" : "ui.label.class.assign";
    return [t(verb, { name: item.name }), t("ui.picker.images", { count }), place < 9 ? t("ui.label.class.key", { key: place + 1 }) : null].filter(Boolean).join(", ");
  }

  /**
   * Write the saving / saved / error state.
   * @param {"saving"|"saved"|"error"} state - what the writes are doing.
   * @param {Error} [error] - the error, for "error".
   */
  function paintSave(state, error) {
    const box = q("#label-save");
    box.dataset.state = state;
    if (state === "error") {
      const text = error?.status === 0 ? t("ui.label.save.offline") : t("ui.label.save.failed", { reason: error ? errorText(error) : "" });
      const gone = error?.code === "project_not_found";
      const action = canRetry(error)
        ? el("button", { type: "button", class: "btn btn-secondary", text: t("ui.retry"), onclick: () => retryLast?.() })
        : gone
          ? el("a", { class: "btn btn-secondary", href: "#/projects", text: t("ui.soon.go_projects"), onclick: () => setCurrentProject(null) })
          : null;
      box.replaceChildren(el("span", { class: "save-icon", "aria-hidden": "true" }, icon("warning")), el("span", { text }), ...(action ? [action] : []));
    } else {
      retryLast = null;
      box.replaceChildren(el("span", { class: "save-icon", "aria-hidden": "true" }, state === "saved" ? icon("check") : null), el("span", { text: t(`ui.label.save.${state}`) }));
    }
  }

  /**
   * Show the queue count and enable the buttons that depend on the position.
   */
  function paintQueue() {
    const { total } = queue.state();
    const index = queue.index();
    q("#label-position").textContent = index < 0 ? t("ui.label.queue.empty") : t("ui.label.position", { index: formatNumber(index + 1), total: formatNumber(total) });
    q("#label-prev").disabled = index <= 0;
    q("#label-next").disabled = index < 0 || index >= total - 1;
    q("#label-queue-count").textContent = t("ui.data.count", { count: total });
    reviewFilter.setOrderReady(queue.state().orderReady);
    if (!queue.state().loading) {
      filters.announce(total);
    }
  }

  /**
   * Show the zoom and enable the zoom buttons.
   * @param {number} zoom - 1 is "fit".
   */
  function paintZoom(zoom) {
    q("#label-zoom").textContent = `${new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 }).format(zoom)}×`;
    q("#label-fit").disabled = zoom === 1;
    q("#label-zoom-out").disabled = zoom === 1;
  }

  /**
   * Draw the "current label" strip of the image on screen (the class, how it was set and when) and the Info tab.
   */
  function paintCurrent() {
    const image = queue.current();
    const holder = q("#label-current");
    const item = image?.label ? byId.get(image.label.class_id) : null;
    holder.classList.toggle("is-labeled", Boolean(item));
    holder.style.setProperty("--c", item ? item.color : "transparent");
    q("#label-clear").disabled = !item;
    q("#label-undo").disabled = !session.canUndo();
    const guess = image && !item && openSuggestion?.image_id === image.id && !hiddenHeld(image) ? openSuggestion : null;
    paintHeld(image && !item ? image : null);
    const guessed = guess && guess.level !== DONT_KNOW ? (byId.get(guess.class_id) ?? null) : null;
    if (guess) {
      outline.show(guess.level);
    } else {
      outline.hide();
    }
    if (!image) {
      holder.replaceChildren();
      info.update(null);
      return;
    }
    let how = "";
    const cached = item ? session.cached(image.id) : null;
    const source = item ? (image.label.source ?? cached?.source ?? "human") : null;
    if (item) {
      how = [t(`ui.label.source.${source}`), cached?.via === "batch" ? t("ui.label.source.batch") : null, cached?.at ? formatDate(cached.at) : null].filter(Boolean).join(" · ");
    }
    info.update({
      name: image.name,
      size: t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }),
      position: t("ui.label.position", { index: formatNumber(queue.index() + 1), total: formatNumber(queue.state().total) }),
      item: item ?? null,
      source,
      via: cached?.via ?? null,
      how,
      hasReference: Boolean(image.reference),
      history: historyLines(session.cached(image.id), byId),
      rejected: (session.cached(image.id)?.rejected ?? [])
        .filter((row) => !row.forgotten_at && byId.has(row.class_id))
        .map((row) => ({ item: byId.get(row.class_id), model: row.model, at: row.at })),
      suggestion: guess
        ? {
            item: guessed,
            level: guess.level,
            anomaly: project.type === ANOMALY,
            second: byId.get(guess.top[1]?.class_id) ?? null,
            model: guess.model,
            near: guess.near.filter((example) => byId.has(example.class_id)).map((example) => ({ imageId: example.image_id, item: byId.get(example.class_id) })),
          }
        : null,
    });
    if (!item) {
      // the sentence "no label yet" is dropped next to a suggestion: the chip and the answers already say it, and the
      // room goes to the chip and the note of the rejected classes
      holder.replaceChildren(
        ...(guess
          ? [strip(guess, guessed), answerButtons(guessed), rejectedLine(guess, guessed)].filter(Boolean)
          : [el("span", { class: "current-state", text: t("ui.label.current.none") })]),
      );
      return;
    }
    holder.replaceChildren(
      el("span", { class: "current-state", text: t("ui.label.current.is") }),
      personChip(item, { source, via: cached?.via ?? null, extra: "current-chip" }),
      el("span", { class: "muted current-how", text: how }),
    );
  }

  /**
   * Build the chip of the suggestion in the strip; it is described by the note of the classes rejected there.
   * @param {Object} guess - the suggestion on screen.
   * @param {Object|null} guessed - the suggested class, or null.
   * @returns {HTMLElement} the chip.
   */
  function strip(guess, guessed) {
    const chip = suggestionChip(guessed, guess.level, "", rejectedItems(guess), project.type === ANOMALY);
    if (rejectedItems(guess).length > 0) {
      chip.setAttribute("aria-describedby", "label-suggest-note");
    }
    return chip;
  }

  /**
   * Give the classes the person rejected on the image of a suggestion (those that still exist).
   * @param {Object} guess - the suggestion.
   * @returns {Array<Object>} the classes.
   */
  function rejectedItems(guess) {
    const label = session.cached(queue.current()?.id);
    const forgotten = new Set((label?.rejected ?? []).filter((row) => row.forgotten_at).map((row) => row.class_id));
    return (guess.rejected ?? []).filter((id) => !forgotten.has(id)).map((id) => byId.get(id)).filter(Boolean);
  }

  /**
   * Build the line under the chip that says the suggestion is a second guess ("You rejected Snow before.").
   * @param {Object} guess - the suggestion.
   * @param {Object|null} guessed - the suggested class, or null when every class was rejected.
   * @returns {HTMLElement|null} the line, or null when nothing was rejected there.
   */
  function rejectedLine(guess, guessed) {
    const text = rejectedNote(rejectedItems(guess), guessed === null && !guess.class_id);
    return text ? el("p", { class: "suggest-note", id: "label-suggest-note", title: text }, el("span", { "aria-hidden": "true" }, icon("x_circle")), el("span", { text })) : null;
  }

  /**
   * Forget the rejections of a class on the image on screen (Info > Rejected > Forget), with Undo.
   * @param {string} classId - the class.
   * @returns {Promise<void>} resolves when the API has answered.
   */
  async function forget(classId) {
    const image = queue.current();
    if (!image) {
      return;
    }
    const rows = (session.cached(image.id)?.rejected ?? []).filter((row) => !row.forgotten_at);
    const index = rows.findIndex((row) => row.class_id === classId);
    const outcome = await session.forget(image.id, classId);
    if (signal.aborted || queue.current()?.id !== image.id) {
      return;
    }
    paintCurrent();
    if (outcome.status !== "ok") {
      showToast(t("ui.review.not_saved"), { kind: "error", plain: true, actionLabel: t("ui.retry"), onAction: () => forget(classId) });
      return;
    }
    info.focusRejected(index);
    showToast(t("ui.label.rejected.forgotten"), {
      kind: "ok",
      plain: true,
      actionLabel: t("ui.label.undo"),
      timeout: 6000,
      onAction: async () => {
        await session.forget(image.id, classId, true);
        if (queue.current()?.id === image.id) {
          paintCurrent();
        }
      },
    });
  }

  /**
   * Tell whether an image is kept to measure (a reference nobody has seen): its suggestion is held back.
   * @param {Object|null} image - the image of the queue.
   * @returns {boolean} true when it measures.
   */
  function isHeld(image) {
    return Boolean(image?.reference && !image.reference.seen);
  }

  /**
   * Tell whether the suggestion of an image kept to measure is still hidden (the person did not ask to see it).
   * @param {Object} image - the image of the queue.
   * @returns {boolean} true while it stays blind.
   */
  function hiddenHeld(image) {
    return isHeld(image) && !revealed.has(image.id);
  }

  /**
   * Draw the band above the image when it is kept to measure and the review includes it.
   * @param {Object|null} image - the image on screen without a label, or null.
   */
  function paintHeld(image) {
    const shown = Boolean(image && includeHeld && isHeld(image));
    heldStrip.hidden = !shown;
    if (!shown) {
      heldStrip.replaceChildren();
      return;
    }
    heldStrip.replaceChildren(
      el("span", { class: "held-icon", "aria-hidden": "true" }, icon("warning")),
      el("span", { class: "held-text", text: t("ui.review.held_strip") }),
      ...(revealed.has(image.id)
        ? []
        : [el("button", { type: "button", class: "btn btn-secondary", text: t("ui.review.show_suggestion"), onclick: () => { revealed.add(image.id); loadSuggestion(image); paintCurrent(); } })]),
    );
  }

  /**
   * Build the buttons that answer the suggestion on screen: Accept, another class and Reject; a Don't know offers
   * only "Pick a class" (it has no guess to accept or reject).
   * @param {Object|null} guessed - the suggested class, or null for Don't know.
   * @returns {HTMLElement} the group of buttons.
   */
  function answerButtons(guessed) {
    return el(
      "span",
      { class: "answer-buttons", role: "group", "aria-label": t("ui.review.answers") },
      guessed ? el("button", { type: "button", class: "btn btn-primary", text: t("ui.review.accept"), title: t("ui.review.accept_key"), onclick: accept }) : null,
      el(
        "button",
        { type: "button", class: "btn btn-secondary answer-pick", onclick: () => openSearch() },
        el("span", { class: "answer-long", text: t(guessed ? "ui.review.pick" : "ui.review.pick_class") }),
        el("span", { class: "answer-short", text: t(guessed ? "ui.review.pick_short" : "ui.review.pick_class_short") }),
      ),
      guessed ? el("button", { type: "button", class: "btn btn-secondary", text: t("ui.review.reject"), title: t("ui.review.reject_key"), onclick: reject }) : null,
    );
  }

  /**
   * Open or close the queue of images (the choice is kept in this browser).
   * @param {boolean} open - true to show the queue.
   */
  function setQueueOpen(open) {
    queueOpen = open;
    writeSetting(QUEUE_KEY, open ? "open" : "closed");
    q("#label-layout").dataset.queue = open ? "open" : "closed";
    q("#label-queue-panel").hidden = !open;
    rail.setPressed("queue", open);
    rail.setLabel("queue", open ? "ui.label.queue.hide" : "ui.label.queue.show");
    if (open) {
      queue.reveal();
    }
  }

  /**
   * Make a class from a name typed in the picker, add it to every list on the screen and give it to the image.
   * @param {string} name - the name typed.
   * @returns {Promise<void>} resolves when the class exists; rejects with the refusal of the API.
   */
  async function createClass(name) {
    const made = await api(`${base}/classes`, { method: "POST", body: { name }, quiet: true });
    classes.push(made);
    byId.set(made.id, made);
    picker.setClasses([...classes]);
    queue.setClasses(classes);
    filters.setClasses(classes);
    progress.setClasses(classes);
    showToast(t("ui.label.class_created", { name: made.name }), { kind: "ok" });
    assign(made, "key");
  }

  /**
   * Change the label shown for an image everywhere (strip, counts, current strip, picker), before the API answers.
   * @param {Object} image - the image of the queue.
   * @param {string|null} classId - the new class, or null for none.
   * @param {string} [source] - how the person decided (`human`, `corrected` or `confirmed`).
   */
  function apply(image, classId, source = "human") {
    const before = image.label?.class_id ?? null;
    if (before === classId) {
      return;
    }
    const counts = { ...summary.per_class };
    if (before !== null) {
      counts[before] = Math.max(0, (counts[before] ?? 0) - 1);
    }
    if (classId !== null) {
      counts[classId] = (counts[classId] ?? 0) + 1;
    }
    const labeled = summary.labeled + (classId !== null ? 1 : 0) - (before !== null ? 1 : 0);
    summary = { ...summary, per_class: counts, labeled, unlabeled: summary.total_images - labeled };
    queue.setLabel(image.id, classId === null ? null : { class_id: classId, source, rev: session.cached(image.id)?.rev ?? 0 });
    progress.update(summary);
    picker.setCounts(counts);
    if (endNote) {
      showEnd();
    }
    if (queue.current()?.id === image.id) {
      picker.setCurrent(classId);
      paintCurrent();
    }
  }

  /**
   * Fetch the true numbers a moment after the last write (also catches changes made in another tab).
   */
  function scheduleSummary() {
    window.clearTimeout(summaryTimer);
    summaryTimer = window.setTimeout(refreshSummary, SUMMARY_DELAY_MS);
  }

  /**
   * Read the summary from the API and redraw the progress and the counts.
   */
  async function refreshSummary() {
    try {
      summary = await readSummary();
      progress.update(summary);
      picker.setCounts(summary.per_class);
      if (endNote) {
        showEnd();
      }
      review = (await readReview()) ?? review;
      reviewFilter.setCounts(review, loadedModel);
      paintLegend();
      checkVersion();
      paintCurrent();
      learn.refresh();
    } catch (error) {
      /* the numbers on screen stay; the next write or focus asks again */
    }
  }

  /**
   * Read again what the open image gets from the first version: its suggestion (chip, level, outline) and its score
   * map were asked for before any version existed, so they would stay empty until another image was opened.
   */
  function readOpenAgain() {
    const image = queue.current();
    if (!image || image.label) {
      return;
    }
    suggestions.forget(image.id);
    loadSuggestion(image);
    where?.setImage(image.id);
  }

  /**
   * Compare the version the suggestions come from now with the one on screen. The first version just fills the list
   * (nothing was under the hands of the person); a newer one changes the line of the model to "Updated by mN" with
   * Show, and the list, the open image and the focus stay as they are until the person presses it.
   */
  function checkVersion() {
    const latest = review?.model ?? null;
    if (latest === null) {
      return;
    }
    if (loadedModel === null) {
      loadedModel = latest;
      hasModel = true;
      reviewFilter.setModel(true);
      reviewFilter.setCounts(review, loadedModel);
      paintLegend();
      if (filter.kind === "review" && queue.state().total === 0) {
        queue.reload(filter);  // the "Learn first" empty state is replaced in place by the list
      } else {
        readOpenAgain();
      }
      return;
    }
    reviewFilter.setNewer(latest === loadedModel ? null : latest);
  }

  /**
   * Show the suggestions of a newer version (Show, Shift+N): the list and the counts are read again for the same
   * filter, the open image is selected again (else the nearest next by its old place) at the same scroll offset, and
   * its suggestion is drawn again. A label already stored is never touched.
   * @param {number} model - the version to show.
   * @returns {Promise<void>} resolves when the list is in; rejects when it could not be read (the line stays).
   */
  async function showNewer(model) {
    const image = queue.current();
    const keep = image ? { id: image.id, index: queue.index() } : { id: "", index: 0 };
    suggestions.clear();
    const loaded = await queue.reload(filter, keep);
    if (!loaded) {
      throw new Error("not loaded");
    }
    if (!queue.focus()) {
      q("#label-canvas .canvas")?.focus({ preventScroll: true });  // the focus stays on the open image
    }
    loadedModel = model;
    review = (await readReview()) ?? review;
    reviewFilter.setCounts(review, loadedModel);
    paintLegend();
    checkVersion();
  }

  /**
   * Show a note under the label strip (end of the queue, everything labelled), with an optional button.
   * @param {string|null} text - the text, or null to hide the note.
   * @param {{label: string, onClick: Function}} [action] - a button.
   */
  function showNote(text, action) {
    endNote = false;
    const note = q("#label-note");
    note.hidden = text === null;
    note.replaceChildren(...(text === null ? [] : [el("span", { text }), action ? el("button", { type: "button", class: "btn btn-secondary", text: action.label, onclick: action.onClick }) : null].filter(Boolean)));
  }

  /**
   * Show the empty state of the list where the image was (one sentence and the one button that helps), or hide it.
   * @param {string|null} text - the sentence, or null to hide the empty state.
   * @param {{label: string, onClick: Function}} [action] - the button.
   */
  function showEmptyState(text, action) {
    q("#label-empty-state").hidden = text === null;
    if (text !== null) {
      q("#label-empty-state-text").textContent = text;
      const button = q("#label-empty-state-action");
      button.textContent = action.label;
      button.onclick = action.onClick;
    }
  }

  /**
   * Open an image of the queue on screen.
   * @param {number} index - its position (-1 when the queue is empty).
   * @param {Object|null} image - the image.
   */
  function showImage(index, image) {
    showNote(null);
    showEmptyState(null);
    q("#label-save").hidden = !image;
    q("#label-picker-host").inert = !image;  // no class can be given to an image that is not in the list
    paintQueue();
    q("#label-name").textContent = image ? image.name : "";
    q("#label-name").title = image ? image.name : "";  // the full name when a phone shortens it
    q("#label-sep").hidden = !image;
    q("#label-dimensions").textContent = image ? t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }) : "";
    picker.setCurrent(image?.label?.class_id ?? null);
    openSuggestion = null;
    paintCurrent();
    if (image && !image.label) {
      loadSuggestion(image);
    }
    if (!image) {
      where?.setImage(null);
      region?.setImage(null);
      canvas.clear();
      q("#label-canvas").classList.add("is-empty");
      showListEmpty();
      return;
    }
    q("#label-canvas").classList.remove("is-empty");
    const item = image.label ? byId.get(image.label.class_id) : null;
    where?.setImage(image.id);
    region?.setImage(image);
    canvas.show({ thumb: `/api/images/${image.id}/thumb`, src: `/api/images/${image.id}/file`, alt: item ? `${image.name}, ${item.name}` : image.name, width: image.width, height: image.height });
    for (let step = 1; step <= PRELOAD_AHEAD; step += 1) {
      const next = queue.itemAt(index + step);
      if (next) {
        canvas.preload(`/api/images/${next.id}/file`);
        session.load(next.id).catch(() => undefined);
      }
    }
    const wrote = session.changes();
    session.load(image.id).then(
      (info) => {
        if (signal.aborted || queue.current()?.id !== image.id || session.changes() !== wrote) {
          return;  // or a write was queued since the read began: the read shows the label as it was before it
        }
        if (takeLabel(image, info)) {  // another tab changed it since the list was loaded
          picker.setCurrent(info.classId);
          scheduleSummary();
        }
        paintCurrent();
      },
      () => undefined,
    );
  }

  /**
   * Read the suggestion of the image on screen and show it (over the image, in the strip and in the Info tab).
   * @param {Object} image - the image of the queue (nobody has labeled it).
   * @returns {Promise<void>} resolves when it is shown (or there is none).
   */
  async function loadSuggestion(image) {
    if (hiddenHeld(image)) {
      return;  // kept to measure: nothing is even read until the person presses "Show suggestion"
    }
    const found = await suggestions.load(image.id, includeHeld);
    if (signal.aborted || queue.current()?.id !== image.id || image.label || !found?.has_suggestion) {
      return;
    }
    openSuggestion = found;
    paintCurrent();
  }

  /**
   * Tell whether Enter or A can accept the suggestion on screen: it names a class, and nobody labeled the image.
   * @returns {boolean} true when there is a suggestion to accept.
   */
  function canAccept() {
    return hasSuggestion() && openSuggestion.level !== DONT_KNOW && byId.has(openSuggestion.class_id);
  }

  /**
   * Tell whether the suggestion on screen can be answered: there is one, shown, and nobody labeled the image.
   * @returns {boolean} true when there is a suggestion to answer.
   */
  function hasSuggestion() {
    const image = queue.current();
    return Boolean(image && !image.label && openSuggestion?.image_id === image.id && !hiddenHeld(image));
  }

  /**
   * Tell whether X can reject the suggestion on screen: it offers a class (a "Don't know" offers none, so there is
   * nothing to reject; the server refuses it too).
   * @returns {boolean} true when there is a suggestion with a class to reject.
   */
  function canReject() {
    return hasSuggestion() && openSuggestion.level !== DONT_KNOW;
  }

  /**
   * Accept the suggestion on screen as it is: it becomes a label, `confirmed`, and the next image opens.
   */
  function accept() {
    if (canAccept()) {
      answer(queue.current(), "accept", openSuggestion.class_id);
    }
  }

  /**
   * Reject the suggestion on screen: the image goes back to "To label" (a reject is never a negative example).
   */
  function reject() {
    if (canReject()) {
      answer(queue.current(), "reject", null);
    }
  }

  /**
   * Move the counts of the review at once (the summary corrects them after the write).
   * @param {string|null} level - the level of the suggestion answered.
   * @param {"to_label"|"labeled"} to - the bucket the image goes to.
   * @param {number} step - -1 when it leaves the review, 1 when an undo brings it back.
   */
  function shiftReview(level, to, step) {
    if (!review) {
      return;
    }
    review = { ...review, to_review: Math.max(0, review.to_review + step), [to]: Math.max(0, review[to] - step) };
    if (level && level in review) {
      review[level] = Math.max(0, review[level] + step);
    }
    reviewFilter.setCounts(review, loadedModel);
    paintLegend();
  }

  /**
   * Open the image now at a place of the queue (after one left it), or say that the list is done.
   * @param {number} index - the place.
   */
  async function openAt(index) {
    if (!queue.itemAt(index)) {
      await queue.loadMore();
    }
    if (queue.itemAt(index)) {
      queue.select(index);
    } else if (queue.itemAt(index - 1)) {
      queue.select(index - 1);
    } else {
      showImage(-1, null);
    }
  }

  /**
   * Say what an answer did, with Undo (U or Ctrl+Z).
   * @param {"accept"|"correct"|"reject"} action - the answer.
   * @param {string|null} classId - the class it gave, or null for a reject.
   * @param {boolean} held - true when the image was kept to measure (it left the measure).
   * @param {string|null} [shown] - the class the rejected suggestion offered (the next learning skips it here).
   */
  function sayAnswered(action, classId, held, shown = null) {
    const name = classId ? (byId.get(classId)?.name ?? classId) : "";
    const refused = shown && byId.has(shown) ? t("ui.review.rejected_class", { name: byId.get(shown).name }) : t("ui.review.rejected");
    const said = { accept: t("ui.review.accepted", { name }), correct: t("ui.review.corrected", { name }), reject: refused }[action];
    const text = held && action !== "reject" ? `${said} ${t("ui.review.left_measure")}` : said;
    showToast(text, { kind: "ok", plain: true, group: "review-answer", actionLabel: t("ui.label.undo"), onAction: undo, timeout: 6000 });
  }

  /**
   * Answer the suggestion of an image: in "Suggestions to review" the image leaves the list at once and the next one
   * opens; the write follows, and a failed one puts the image back at its place.
   * @param {Object} image - the image of the queue.
   * @param {"accept"|"correct"|"reject"} action - the answer.
   * @param {string|null} classId - the class (the suggested one for accept, another for correct, null for reject).
   * @returns {Promise<void>} resolves when the API has answered.
   */
  async function answer(image, action, classId) {
    const level = openSuggestion?.level ?? image.suggestion?.level ?? null;
    const run = openSuggestion?.image_id === image.id ? (openSuggestion.run ?? null) : null;
    const shown = openSuggestion?.image_id === image.id ? (openSuggestion.class_id ?? null) : null;
    const held = isHeld(image);
    const suggestion = image.suggestion ?? null;
    const removed = filter.kind === "review" ? queue.remove(image.id) : null;
    if (action !== "reject") {
      apply(image, classId, action === "accept" ? "confirmed" : "corrected");
    } else if (!removed) {
      queue.update(image.id, { suggestion: null });
    }
    shiftReview(level, action === "reject" ? "to_label" : "labeled", -1);
    suggestions.forget(image.id);
    openSuggestion = null;
    answered.set(image.id, { image, index: removed?.index ?? null, suggestion, action });
    if (removed?.wasCurrent) {
      openAt(removed.index);
    } else if (!removed && autoAdvance) {
      advance();
    } else {
      paintCurrent();
    }
    const outcome = await session.answer(image.id, action, classId, run);
    if (signal.aborted) {
      return;
    }
    if (outcome.status === "ok") {
      if (!removed && outcome.label.classId !== null) {
        queue.setLabel(image.id, { class_id: outcome.label.classId, source: outcome.label.source, rev: outcome.label.rev });
      }
      sayAnswered(action, classId, held, shown);
      scheduleSummary();
      return;
    }
    answered.delete(image.id);
    if (removed) {
      queue.select(queue.restore({ ...image, label: null, suggestion }, removed.index));
    } else {
      queue.update(image.id, { label: null, suggestion });
      goTo(image.id);
    }
    refreshSummary();
    if (outcome.status === "changed") {
      changedUnder(image, action, outcome.model);
    } else if (outcome.status === "conflict") {
      showToast(t("ui.label.undo.conflict"), { kind: "error" });
    } else {
      showToast(t("ui.review.not_saved"), { kind: "error", plain: true, actionLabel: t("ui.retry"), onAction: () => answer(queue.current() ?? image, action, classId) });
    }
  }

  /**
   * Say that an answer was refused because a newer version replaced the suggestion: nothing was stored, the strip is
   * drawn again with the new suggestion and the focus goes back to the button the person pressed.
   * @param {Object} image - the image answered (back at its place).
   * @param {"accept"|"correct"|"reject"} action - the answer refused.
   * @param {number|null} model - the version the suggestion comes from now.
   * @returns {Promise<void>} resolves when the new suggestion is drawn.
   */
  async function changedUnder(image, action, model) {
    showToast(t("error.suggestion_changed", { model: model ?? "" }), { kind: "error", plain: true });
    if (model !== null && model !== loadedModel) {
      reviewFilter.setNewer(model);
    }
    suggestions.forget(image.id);
    await loadSuggestion(image);
    const wanted = action === "accept" ? ".answer-buttons .btn-primary" : ".answer-buttons .btn:last-child";
    q(`#label-current ${wanted}`)?.focus();
  }

  /**
   * Take the classes out of the filter ("Show all classes" of an empty list); the segment stays.
   */
  function showAllClasses() {
    classIds = [];
    filter = withClassIds(filter, []);
    keepClassesInRoute(filter, classes);
    filters.set(filter);
    queue.reload(filter);
    refreshSummary();
  }

  /**
   * Say why the list is empty, with the one button that helps (the sentence and the button come from `emptyList`).
   */
  function showListEmpty() {
    const classNames = classIds.map((id) => byId.get(id)?.name).filter(Boolean);
    const empty = emptyList({ kind: filter.kind, hasModel, level: filter.level ?? null, includeHeld, review, waiting: summary?.unlabeled ?? 0, classNames });
    showEmptyState(empty.text, { label: empty.label, onClick: () => (empty.next === null ? learn.button.querySelector("button")?.focus() : empty.next.classes ? showAllClasses() : chooseReview(empty.next)) });
  }

  /**
   * Go to an image that is in the queue (used after a conflict, an error or an undo).
   * @param {string} imageId - the image id.
   */
  function goTo(imageId) {
    const index = queue.indexOfId(imageId);
    if (index !== -1 && index !== queue.index()) {
      queue.select(index);
    }
  }

  /**
   * Open the next image, or say that the queue ended.
   */
  async function advance() {
    if (await queue.move(1)) {
      return;
    }
    if (filter.kind === "review") {
      if (queue.state().total === 0) {
        showReviewEmpty();
      } else {
        showNote(t("ui.review.end", { count: formatNumber(queue.state().total) }), { label: t("ui.label.end.reload"), onClick: () => queue.reload(filter) });
      }
      return;
    }
    showEnd();
  }

  /**
   * Say that the list ended, from the counts now: how many images are still not labeled, that the job is done, or
   * that everything is. The note follows the counts while it is on screen (`endNote`).
   */
  function showEnd() {
    if (summary.unlabeled > 0) {
      showNote(t("ui.label.end.more", { count: summary.unlabeled }), filter.kind === "unlabeled" ? { label: t("ui.label.end.reload"), onClick: () => queue.reload(filter) } : { label: t("ui.label.end.show_unlabeled"), onClick: () => { filter = withClassIds({ kind: "unlabeled", classIds: [] }, classIds); filters.set(filter); queue.reload(filter); } });
    } else if (scope?.job != null) {
      const next = scopeInfo.jobs[scopeInfo.jobs.indexOf(scope.job) + 1];
      showNote(
        t("ui.label.end.job_done", { job: scope.job }),
        next === undefined ? { label: t("ui.label.go_data"), onClick: () => { window.location.hash = sectionHref("data"); } } : { label: t("ui.label.end.next_job", { job: next }), onClick: () => goToJob(next) },
      );
    } else {
      showNote(t("ui.label.end.done"), { label: t("ui.label.go_data"), onClick: () => { window.location.hash = sectionHref("data"); } });
    }
    endNote = true;
  }

  /**
   * Open the Label screen on another job of the same task.
   * @param {number} job - the job number.
   */
  function goToJob(job) {
    window.location.hash = sectionHref("label", scope.task, job);
  }

  /**
   * Open the Label screen on another scope (the Task and Job selects of the header) and keep it for next time.
   * @param {{task: number|null, job: number|null}} next - the scope chosen.
   */
  function changeScope(next) {
    writeSetting(scopeMemory, formatScope(next));
    window.location.hash = sectionHref("label", next.task, next.job);
  }

  const scopeBar = createScopeBar({ projectId: project.id, type: project.type, onChange: changeScope });
  scopeBar.setTasks(tasks);
  scopeBar.set(scope ?? WHOLE);

  /**
   * Show the scope in the header: the Task and Job selects and, on a job, the buttons for the previous and the next one.
   */
  function paintScope() {
    const holder = q("#label-scope");
    holder.hidden = false;
    scopeBar.refresh();
    const strip = scope?.job != null && scopeInfo !== null ? createScopeStrip({ task: scopeInfo.task, job: scope.job, jobs: scopeInfo.jobs, onJob: goToJob }) : null;
    holder.replaceChildren(scopeBar.element, ...(strip ? [strip] : []));
  }

  /**
   * Ask what to do when someone else labelled the image first, in plain words.
   * @param {Object} image - the image.
   * @param {string|null} wanted - the class the person chose (null: they wanted to clear the label).
   * @param {{classId: string|null}} current - the label that is there now.
   */
  function askConflict(image, wanted, current) {
    const mine = wanted === null ? null : byId.get(wanted)?.name;
    const theirs = current.classId === null ? null : (byId.get(current.classId)?.name ?? current.classId);
    let key = "ui.label.conflict.body";
    if (wanted === null) {
      key = "ui.label.conflict.body_clear";
    } else if (theirs === null) {
      key = "ui.label.conflict.body_cleared";
    }
    const overwrite = wanted === null ? t("ui.label.conflict.overwrite_clear") : t("ui.label.conflict.overwrite", { name: mine });
    openDialog({
      title: t("ui.label.conflict.title"),
      body: el("div", { class: "form" }, el("p", { text: t(key, { mine: mine ?? "", theirs: theirs ?? "" }) }), el("p", { class: "muted", text: t("ui.label.conflict.hint") })),
      actions: [
        { label: theirs === null ? t("ui.label.conflict.keep_none") : t("ui.label.conflict.keep", { name: theirs }), kind: "secondary" },
        { label: overwrite, kind: "primary", onClick: () => commit(image, wanted, false) },
      ],
    });
  }

  /**
   * Save the class of an image, drawn at once, and correct the screen from what the API answers.
   * @param {Object} image - the image.
   * @param {string|null} classId - the class, or null to clear the label.
   * @param {boolean} [moveOn=false] - open the next image right away (auto-advance).
   * @param {"human"|"corrected"|"confirmed"} [source] - how the person decided (see `assign`).
   * @param {"click"|"key"|null} [how] - how the person picked the class, kept with the label.
   * @returns {Promise<void>} resolves when the API has answered.
   */
  async function commit(image, classId, moveOn = false, source = "human", how = null) {
    const before = image.label?.class_id ?? null;
    apply(image, classId, source);
    if (moveOn) {
      advance();
    }
    const outcome = await session.write(image.id, classId, source, how);
    if (signal.aborted) {
      return;
    }
    if (outcome.status === "ok") {
      const item = image.label;
      if (item) {
        queue.setLabel(image.id, { ...item, rev: outcome.label.rev, source: outcome.label.source ?? item.source });
      }
      if (before !== null && classId !== null && outcome.before !== null && outcome.before !== classId) {
        sayChanged(outcome.before, classId);  // a class a person had given was replaced: say it, with Undo
      }
      paintCurrent();
    } else if (outcome.status === "conflict") {
      queue.setLabel(image.id, outcome.current.classId === null ? null : { class_id: outcome.current.classId, source: outcome.current.source, rev: outcome.current.rev });
      goTo(image.id);
      picker.setCurrent(outcome.current.classId);
      paintCurrent();
      refreshSummary();
      askConflict(image, classId, outcome.current);
    } else {
      apply(image, before);
      goTo(image.id);
      retryLast = () => commit(image, classId, false, source, how);
    }
  }

  /**
   * Label the image on screen with a class (the picker, the number keys and the recent row all end here).
   * @param {{id: string}} item - the class.
   * @param {"click"|"key"} [how] - with the pointer or with a key.
   */
  function assign(item, how = "click") {
    const image = queue.current();
    if (!image) {
      return;
    }
    recent = pushRecent(project.id, item.id);
    picker.setRecent(recent);
    if (image.label?.class_id === item.id) {
      if (autoAdvance) {
        advance();
      }
      return;
    }
    if (canAccept()) {
      answer(image, openSuggestion.class_id === item.id ? "accept" : "correct", item.id);  // a class over a suggestion
      return;
    }
    if (filter.kind === "review" && !image.label) {
      // Don't know, or a suggestion still hidden: a plain label by the person, and the image leaves the review
      const removed = queue.remove(image.id);
      answered.set(image.id, { image, index: removed?.index ?? null, suggestion: image.suggestion ?? null });
      shiftReview(image.suggestion?.level ?? null, "labeled", -1);
      apply(image, item.id, "human");
      if (removed?.wasCurrent) {
        openAt(removed.index);
      }
      session.write(image.id, item.id, "human", how).then((outcome) => {
        if (outcome.status !== "ok" && removed && !signal.aborted) {
          queue.select(queue.restore({ ...image, label: null }, removed.index));
          refreshSummary();
        }
      });
      return;
    }
    commit(image, item.id, autoAdvance, "human", how);
  }

  /**
   * Give the name of a class for a sentence (its id when the class is gone).
   * @param {string} classId - the class id.
   * @returns {string} the name.
   */
  function nameOf(classId) {
    return byId.get(classId)?.name ?? classId;
  }

  /**
   * Say that this screen replaced a class a person had given, with Undo.
   * @param {string} from - the class it had.
   * @param {string} to - the class it has now.
   */
  function sayChanged(from, to) {
    showToast(t("ui.label.changed", { from: nameOf(from), to: nameOf(to) }), { kind: "info", actionLabel: t("ui.label.undo"), onAction: undo, timeout: 6000 });
  }

  /**
   * Warn that the label of an image changed while this screen did not touch it (another tab, a batch in Data), and
   * offer to put the class back. The warning stays until it is closed.
   * @param {Object} image - the image of the queue.
   * @param {string} from - the class the screen knew.
   * @param {string} to - the class it has now.
   */
  function warnChanged(image, from, to) {
    showToast(t("ui.label.changed_elsewhere", { from: nameOf(from), to: nameOf(to) }), {
      kind: "warn",
      timeout: 0,
      actionLabel: t("ui.label.undo"),
      onAction: () => commit(image, from, false, "human", "click"),
    });
  }

  /**
   * Take a label read from the API for an image of the queue: when it is not what the queue shows, show it and,
   * when a class a person had given was replaced, warn.
   * @param {Object} image - the image of the queue.
   * @param {{classId: string|null, source: string|null, rev: number}} info - the label read.
   * @returns {boolean} true when it changed.
   */
  function takeLabel(image, info) {
    const shown = image.label?.class_id ?? null;
    if (info.classId === shown) {
      return false;
    }
    queue.setLabel(image.id, info.classId === null ? null : { class_id: info.classId, source: info.source, rev: info.rev });
    if (shown !== null && info.classId !== null) {
      warnChanged(image, shown, info.classId);
    }
    return true;
  }

  /**
   * Take the label off the image on screen (it can be undone).
   */
  function clearLabel() {
    const image = queue.current();
    if (image?.label) {
      commit(image, null, false);
    }
  }

  /**
   * Undo the last change made on this screen and show the image it touched.
   */
  async function undo() {
    const outcome = await session.undo();
    if (signal.aborted) {
      return;
    }
    if (outcome === null) {
      showToast(t("ui.label.undo.nothing"));
      return;
    }
    if (outcome.status === "ok" && outcome.review) {
      const back = answered.get(outcome.imageId);
      answered.delete(outcome.imageId);
      suggestions.forget(outcome.imageId);
      if (back && filter.kind === "review" && queue.indexOfId(outcome.imageId) === -1) {
        // a label took the image out of the measure, and undo cannot give that back
        const reference = back.image.reference && back.action !== "reject" ? { ...back.image.reference, seen: true } : back.image.reference;
        queue.select(queue.restore({ ...back.image, label: null, suggestion: back.suggestion, reference }, back.index ?? 0));
      } else {
        queue.update(outcome.imageId, { label: null, suggestion: back?.suggestion ?? null });
        goTo(outcome.imageId);
        if (queue.current()?.id === outcome.imageId) {
          showImage(queue.index(), queue.current());
        }
      }
      showToast(t("ui.label.undo.done"), { kind: "ok" });
      refreshSummary();
    } else if (outcome.status === "ok") {
      const back = answered.get(outcome.imageId);
      answered.delete(outcome.imageId);
      if (back && filter.kind === "review" && outcome.classId === null && queue.indexOfId(outcome.imageId) === -1) {
        queue.restore({ ...back.image, label: null, suggestion: back.suggestion }, back.index ?? 0);
      }
      queue.setLabel(outcome.imageId, outcome.classId === null ? null : { class_id: outcome.classId, source: outcome.label.source ?? "human", rev: outcome.label.rev });
      goTo(outcome.imageId);
      showToast(t("ui.label.undo.done"), { kind: "ok" });
      refreshSummary();
    } else if (outcome.status === "conflict") {
      goTo(outcome.imageId);
      refreshSummary();
      showToast(t("ui.label.undo.conflict"), { kind: "error" });
    } else {
      showToast(t("ui.label.undo.failed", { reason: errorText(outcome.error) }), { kind: "error" });
    }
    paintCurrent();
  }

  /**
   * Put the cursor in the class search (optionally with a letter already typed); the Classes tab opens first when
   * another tab is in front, so the search is never typed into a hidden panel.
   * @param {string} [seed=""] - the first typed character.
   */
  function openSearch(seed = "") {
    if (tabs.current() !== "classes") {
      tabs.show("classes");
    }
    picker.focusSearch(seed);
  }

  // ---------- buttons ----------
  q("#label-prev").addEventListener("click", () => queue.move(-1));
  q("#label-next").addEventListener("click", () => queue.move(1));
  q("#label-zoom-in").addEventListener("click", () => canvas.zoomBy(1));
  q("#label-zoom-out").addEventListener("click", () => canvas.zoomBy(-1));
  q("#label-fit").addEventListener("click", () => canvas.fit());
  q("#label-undo").addEventListener("click", undo);
  q("#label-clear").addEventListener("click", clearLabel);
  q("#label-queue-close").addEventListener("click", () => setQueueOpen(false));
  const auto = q("#label-advance");
  auto.checked = autoAdvance;
  auto.addEventListener("change", () => {
    autoAdvance = auto.checked;
    writeSetting(AUTO_KEY, autoAdvance ? "on" : "off");
  });

  // ---------- keys (listed in the shortcuts dialog, switched off by the Settings choice) ----------
  registerScopedHotkeys(
    [
      { match: (event) => DIGIT.test(event.code) && !event.shiftKey, label: "1–9", description: () => t("ui.label.keys.pick"), handler: (event) => { const item = classes[Number(event.code.slice(-1)) - 1]; if (item) { assign(item, "key"); } } },
      { match: (event) => DIGIT.test(event.code) && event.shiftKey, label: "Shift + 1–9", description: () => t("ui.label.keys.recent"), handler: (event) => { const item = byId.get(recent[Number(event.code.slice(-1)) - 1]); if (item) { assign(item, "key"); } } },
      { codes: ["ArrowLeft"], label: "←", description: () => t("ui.label.keys.previous"), handler: () => queue.move(-1) },
      { codes: ["ArrowRight"], label: "→", description: () => t("ui.label.keys.next"), handler: () => queue.move(1) },
      { codes: ["Backspace", "Delete"], label: "Backspace / Delete", description: () => t("ui.label.keys.clear"), handler: clearLabel },
      { codes: ["KeyZ"], mod: true, label: "Ctrl / ⌘ + Z", description: () => t("ui.label.keys.undo"), handler: undo },
      { match: (event) => event.key === "/" && !event.shiftKey, label: "/", description: () => t("ui.label.keys.search"), handler: () => openSearch() },
      { match: (event) => event.key === "+" || event.key === "=", label: "+", description: () => t("ui.label.keys.zoom_in"), handler: () => canvas.zoomBy(1) },
      { match: (event) => event.key === "-" || event.key === "_", label: "−", description: () => t("ui.label.keys.zoom_out"), handler: () => canvas.zoomBy(-1) },
      { codes: ["Digit0", "Numpad0"], label: "0", description: () => t("ui.label.keys.fit"), handler: () => canvas.fit() },
      { match: (event) => event.key === "Enter" && !event.shiftKey && canAccept() && !event.target.closest?.("button, a, summary"), label: "Enter", description: () => t("ui.label.keys.accept"), handler: accept },
      { match: isAcceptKey, label: "A", description: () => t("ui.label.keys.accept"), handler: accept },
      { match: (event) => event.code === "KeyX" && !event.shiftKey && filter.kind === "review", label: "X", description: () => t("ui.review.keys.reject"), handler: reject },
      { match: (event) => event.code === "KeyU" && !event.shiftKey && filter.kind === "review", label: "U", description: () => t("ui.review.keys.undo"), handler: undo },
      { match: (event) => event.code === "KeyN" && event.shiftKey && reviewFilter.newer() !== null, label: "Shift + N", description: () => t("ui.review.keys.newer"), handler: () => reviewFilter.show() },
      { match: (event) => event.code === "KeyR" && event.shiftKey, label: "Shift + R", description: () => t("ui.review.keys.open"), handler: () => { if (hasModel) { chooseReview({ segment: "review" }); } } },
      ...(where ? [{ match: (event) => event.code === "KeyM" && !event.shiftKey, label: "M", description: () => t("ui.anomaly.where.key"), handler: () => where.toggle() }] : []),
      ...(region ? [{ match: (event) => event.code === "KeyD" && !event.shiftKey, label: "D", description: () => t("ui.anomaly.region.key"), handler: () => region.toggle() }] : []),
      { match: isLetter, label: "A–Z", description: () => t("ui.label.keys.type"), handler: (event) => openSearch(event.key) },
    ],
    signal,
  );

  // ---------- other tabs and languages ----------
  window.addEventListener("focus", () => {
    refreshSummary();
    const image = queue.current();
    if (image) {
      session.load(image.id).then((info) => {
        if (!signal.aborted && queue.current()?.id === image.id && takeLabel(image, info)) {
          picker.setCurrent(info.classId);
          paintCurrent();
        }
      }, () => undefined);
    }
  }, { signal });
  document.addEventListener(
    "cl:language",
    () => {
      paintScope();
      progress.refresh();
      filters.refresh();
      reviewFilter.refresh();
      picker.refresh();
      queue.refresh();
      legend.refresh();
      rail.refresh();
      tabs.refresh();
      tune.refresh();
      paintQueue();
      paintZoom(canvas.zoom());
      paintSave(q("#label-save").dataset.state ?? "saved");
      paintCurrent();
      learn.refreshTexts();
    },
    { signal },
  );

  q("#label-app").hidden = false;
  document.body.dataset.workspace = "label";  // the stylesheet makes the page as tall as the window while it is set
  signal.addEventListener("abort", () => delete document.body.dataset.workspace, { once: true });
  anchorToasts(q(".label-toolbar"), signal);  // the messages (and their Undo) sit above the toolbar, left, off the class panel
  setQueueOpen(queueOpen);
  paintScope();
  paintZoom(1);
  paintSave("saved");
  await queue.reload(filter);
}
