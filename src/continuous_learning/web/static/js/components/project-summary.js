/**
 * What the project pages say about the work. Overview: the next step (one band with the buttons to open Data and
 * Label), three numbers, the card "Labels" (`labels-card.js`), the tasks with how much of each is labeled and the
 * classes with their images. Settings: the annotation types of the project with their
 * counts.
 *
 * The next step is a fixed rule over a few numbers (classes, images, labeled images of the type worked on, the
 * reference labels kept hidden to measure, the suggestions waiting for review and the versions learned): no classes,
 * no images, nothing to label but references, only suggestions left to review, nothing labeled, some labeled, all
 * labeled and ready to learn; once versions exist and nothing is left to label, make the only version current, choose
 * a current version among several or stay up to date. The reference images are not work to be done, so they leave the
 * count of what is left. It never needs the server to decide, so the page
 * answers at once. Only the types that exist can be added to a project; the ones that arrive later are not listed.
 * @module components/project-summary
 */

import { ApiError, api, errorText, report } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { requestTask } from "../shell/image-filter.js";
import { showToast } from "../shell/toast.js";
import { BOX_TYPES, SHAPE_TYPES, loadCatalogue, typePath } from "../shell/types.js";
import { classSwatch } from "./class-chip.js";
import { readMarks } from "./image-flags.js";
import { drawGoalCard, readGoal } from "./goal-card.js";
import { drawLabels, labelsRow, readLikelyBoxes } from "./labels-card.js";
import { markRows } from "./mark-links.js";
import { measureStatus } from "../shell/measure.js";
import { createMenu } from "./menu.js";
import { primaryOf } from "./run-cells.js";
import { labelJob, progressBar } from "./task-list.js";
import { changeTypeDialog } from "./change-type-dialog.js";
import { sectionHref } from "../shell/current-project.js";
import { modelsHref } from "../shell/routes.js";
import { labelableImages, progressFraction } from "../shell/progress.js";

/** The steps whose sentence has a version for the types of boxes and of shapes (`ui.next.<step>.text_boxes`, `.text_shapes`). */
const BOX_STEP_TEXTS = new Set(["classes", "label", "ready", "done"]);

export { labelableImages };

/**
 * Choose the next step of a project.
 * @param {Object} counts - the numbers the rule needs.
 * @param {number} counts.classes - classes of the type worked on.
 * @param {number} counts.images - images of the project.
 * @param {number} counts.labeled - images with a label in that type.
 * @param {number} [counts.references] - images that keep a hidden reference label (they measure; they are not work).
 * @param {number} [counts.toReview] - images with a model suggestion waiting for review (0 for a type without them).
 * @param {number} [counts.toLabel] - images with no label and no suggestion (every image left when the type has no
 *   suggestions to count).
 * @param {number} [counts.versions] - versions learned for the type.
 * @param {boolean} [counts.hasCurrent] - whether one of them is the current version.
 * @param {boolean} [counts.measured] - whether the current version has a measure (false when it ended without one).
 * @returns {"classes"|"images"|"measure"|"label"|"review"|"keep"|"ready"|"done"|"version"|"versions"|"current"|"unmeasured"} no classes yet,
 *   no images yet, every image is a reference, suggestions wait for review and no image is left without one, nothing
 *   labeled yet, some labeled, everything that can be labeled is (and references remain: ready to learn), or every
 *   image labeled; when versions exist and nothing is left to label, "version" (the only one is not current: there is
 *   nothing to choose among), "versions" (several, none current), "current" (up to date) or "unmeasured" (current, but with no measure).
 */
export function pickNextStep({ classes, images, labeled, references = 0, toReview = 0, toLabel = 0, versions = 0, hasCurrent = false, measured = true }) {
  if (classes === 0) {
    return "classes";
  }
  if (images === 0) {
    return "images";
  }
  const work = labelableImages(images, references);
  if (toReview > 0 && toLabel === 0 && labeled < work) {
    return "review";  // the suggestions are what is left to do: keep labeling would send the person past them
  }
  if (labeled === 0) {
    return work === 0 ? "measure" : "label";
  }
  if (labeled < work) {
    return "keep";
  }
  if (versions > 0) {
    if (hasCurrent) {
      return measured ? "current" : "unmeasured";  // already learned and one is pinned: nothing is pending
    }
    return versions === 1 ? "version" : "versions";  // what is left is in Models: pin the only version, or choose one
  }
  return references > 0 ? "ready" : "done";
}

/**
 * Build one number tile.
 * @param {string} label - what it counts.
 * @param {string} value - the number, already formatted.
 * @param {HTMLElement|null} [bar] - a progress bar under the number.
 * @returns {HTMLElement} the tile (a `<div>` with a `dt` and a `dd`, to sit in a `dl`).
 */
function metric(label, value, bar = null) {
  return el("div", { class: "metric" }, el("dt", { class: "metric-label", text: label }), el("dd", { class: "metric-value" }, value, bar));
}

/** The one button of each step but "classes": the address it opens, its icon (null: none) and its words (`ui.next.<step>.action`). */
const STEP_LINKS = {
  images: { href: () => sectionHref("data", null, null, { import: "folder" }), icon: "upload" },
  measure: { href: () => sectionHref("data", null, null, { import: "folder" }), icon: "upload" },
  current: { href: () => sectionHref("data", null, null, { import: "folder" }), icon: "upload" },
  label: { href: () => sectionHref("label"), icon: "tag" },
  keep: { href: () => sectionHref("label"), icon: "tag" },
  review: { href: () => sectionHref("label", null, null, { segment: "review" }), icon: "tag" },
  ready: { href: (projectId) => modelsHref(projectId, "train"), icon: "models" },
  done: { href: (projectId) => modelsHref(projectId, "train"), icon: "models" },
  version: { href: (projectId) => modelsHref(projectId, "versions"), icon: "models" },
  versions: { href: (projectId) => modelsHref(projectId, "versions"), icon: "models" },
  unmeasured: { href: () => sectionHref("evaluate"), icon: null },
};

/**
 * Build the one button of a step, named like what it does: import the images, label, review the suggestions, learn,
 * make the version current. The other areas stay in the sidebar.
 * @param {string} step - the step (see `pickNextStep`), not "classes".
 * @param {string} projectId - the project.
 * @param {Object} counts - the numbers (`toReview` and `firstVersion` are named in the words).
 * @returns {HTMLElement} the link.
 */
function stepLink(step, projectId, counts) {
  const link = STEP_LINKS[step];
  const words = t(`ui.next.${step}.action`, { review: formatNumber(counts.toReview ?? 0), model: counts.firstVersion ?? 1 });
  return el("a", { class: "btn btn-primary", href: link.href(projectId) }, link.icon ? icon(link.icon) : null, words);
}

/** The steps that follow a learning with no current version: the band says how good the newest version is. */
const RESULT_STEPS = new Set(["version", "versions"]);

/**
 * Say how good a version is in one sentence, with a link to Evaluate: its main metric with the 95% interval and the
 * images kept to measure it, or that there is not enough to measure it yet.
 * @param {Object} card - the version card (`number`, `measure`).
 * @returns {HTMLElement} the paragraph.
 */
function resultLine(card) {
  const primary = primaryOf(card.measure);
  const measured = measureStatus(card.measure) === "measured" && primary.estimate;
  const words = measured
    ? t("ui.next.result.measured", {
        model: card.number,
        metric: t(primary.key),
        value: formatDecimal(primary.estimate.value),
        low: formatDecimal(primary.estimate.low),
        high: formatDecimal(primary.estimate.high),
        n: formatNumber(primary.n),
      })
    : t("ui.next.result.not_enough", { model: card.number });
  return el("p", { class: "next-step-result" }, `${words} `, el("a", { href: sectionHref("evaluate"), text: t("ui.next.result.evaluate") }));
}

/**
 * Draw the next step: a band with the title, one sentence and the buttons.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the band needs.
 * @param {Object} data.counts - the numbers (see `pickNextStep`), and `firstVersion`, the number of the first version
 *   (the sentence that asks to make the only version current names it).
 * @param {string} data.kind - "boxes" or "shapes" for a type whose sentences speak of boxes or regions and not of a class, else "".
 * @param {string} data.projectId - the project (for the link to its versions).
 * @param {Object|null} data.newest - the card of the newest version (null when none): after a learning with no current
 *   version, the band says how good it is.
 * @param {Function} data.onAddClasses - called when "Add classes" is pressed.
 */
function drawNextStep(host, { counts, kind, projectId, newest, onAddClasses }) {
  const step = pickNextStep(counts);
  const work = labelableImages(counts.images, counts.references);
  const boxed = kind && BOX_STEP_TEXTS.has(step) ? `_${kind}` : step === "keep" && counts.references > 0 ? "_references" : "";
  const text = t(`ui.next.${step}.text${boxed}`, {
    count: counts.images,
    labeled: formatNumber(counts.labeled),
    total: formatNumber(work),
    all: formatNumber(counts.images),
    references: formatNumber(counts.references),
    left: formatNumber(Math.max(0, work - counts.labeled)),
    percent: formatPercent(progressFraction(counts.labeled, work)),
    review: formatNumber(counts.toReview ?? 0),
    model: counts.firstVersion ?? 1,
  });
  const action = step === "classes"
    ? el("button", { type: "button", class: "btn btn-primary", onclick: onAddClasses }, icon("plus"), t("ui.next.add_classes"))
    : stepLink(step, projectId, counts);
  host.hidden = false;
  host.replaceChildren(
    el(
      "div",
      { class: "next-step-text" },
      el("h2", { class: "section-title", id: "next-step-title", text: `${t("ui.next.title")}: ${t(`ui.next.${step}.title`)}` }),
      el("p", { text }),
      newest && RESULT_STEPS.has(step) ? resultLine(newest) : null,
    ),
    el("div", { class: "next-step-actions" }, action),
  );
  host.setAttribute("aria-labelledby", "next-step-title");
}

/**
 * Draw the numbers of the project (three, and the complete images for a type of boxes).
 * @param {HTMLElement} host - the `dl` to fill.
 * @param {Object} counts - `images`, `labeled`, `references`, `classes`, `tasks` and `complete` (null for a type
 *   without boxes). The labeled tile counts against the images a person can label, as Label, Data and the jobs do.
 */
function drawMetrics(host, counts) {
  const work = labelableImages(counts.images, counts.references);
  host.hidden = false;
  host.replaceChildren(
    metric(t("ui.next.stat.images"), formatNumber(counts.images)),
    metric(
      t("ui.next.stat.labeled"),
      `${formatNumber(counts.labeled)} / ${formatNumber(work)}`,
      progressBar(counts.labeled, work),
    ),
    metric(t("ui.next.stat.classes"), formatNumber(counts.classes)),
    ...(counts.complete === null ? [] : [metric(t("ui.next.stat.complete"), formatNumber(counts.complete))]),
  );
}

/**
 * Build the head row of a small table.
 * @param {Array<{text: string, num?: boolean, hidden?: boolean}>} columns - the columns; `hidden` ones have a name
 *   for screen readers only.
 * @returns {HTMLElement} the `<thead>`.
 */
function tableHead(columns) {
  return el(
    "thead",
    {},
    el(
      "tr",
      {},
      ...columns.map((column) =>
        el("th", { scope: "col", class: column.num ? "num" : column.hidden ? "col-actions" : null }, column.hidden ? el("span", { class: "sr-only", text: column.text }) : column.text),
      ),
    ),
  );
}

/**
 * Run a one-shot action with its button disabled, so a double click does not send it twice.
 * @param {HTMLButtonElement} button - the button that was pressed.
 * @param {Function} action - what to do; it may return a promise.
 * @returns {Promise<void>} resolves when the action ended and the button works again.
 */
async function addOnce(button, action) {
  button.disabled = true;
  try {
    await action();
  } finally {
    button.disabled = false;
  }
}

/**
 * Draw the annotation types of the project and the ones that can be added.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the section needs.
 * @param {Object} data.project - the project with its `typeList` and `type`.
 * @param {number} data.images - the images of the project a person can label (not those kept to measure).
 * @param {Array<{id: string, available: boolean}>} data.catalogue - every type the application knows.
 * @param {Function} data.onAdd - called with a type id to add it to the project.
 * @param {Function} data.onChange - called with a type id to open Change type for it.
 */
function drawTypes(host, { project, images, catalogue, onAdd, onChange }) {  // `images`: the images a person can label
  const own = new Set(project.typeList.map((item) => item.id));
  const rows = project.typeList.map((item) => {
    return el(
      "tr",
      {},
      el("th", { scope: "row", text: t(`ui.type.${item.id}.chip`) }),
      el("td", { class: "num", text: formatNumber(item.classes.length) }),
      el("td", { class: "num", text: `${formatNumber(item.labeled)} · ${formatPercent(progressFraction(item.labeled, images))}` }),
      el("td", {}, progressBar(item.labeled, images, t(`ui.type.${item.id}.chip`))),
      el(
        "td",
        { class: "col-actions" },
        el("button", { type: "button", class: "btn btn-ghost btn-sm type-change", "aria-label": t("ui.project.change_type.named", { type: t(`ui.type.${item.id}.chip`) }), onclick: () => onChange(item.id) }, icon("sliders"), t("ui.project.menu.change_type")),
      ),
    );
  });
  const addable = catalogue.filter((item) => item.available && !own.has(item.id));
  const offers = addable.map((item) =>
    el(
      "li",
      { class: "type-offer" },
      el("span", { class: "type-offer-name", text: t(`ui.type.${item.id}.chip`) }),
      el("span", { class: "muted type-offer-hint", text: t(`ui.type.${item.id}.hint`) }),
      el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: (event) => addOnce(event.currentTarget, () => onAdd(item.id)) }, icon("plus"), t("ui.project.types.add")),
    ),
  );
  host.hidden = false;
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.project.types.title") })),
    el("h3", { class: "types-subtitle", text: t("ui.project.types.own") }),
    el(
      "div",
      { class: "table-frame table-scroll" },
      el(
        "table",
        { class: "table", "aria-label": t("ui.project.types.own") },
        tableHead([
          { text: t("ui.projects.col.type") },
          { text: t("ui.projects.col.classes"), num: true },
          { text: t("ui.projects.col.labeled"), num: true },
          { text: t("ui.project.col.progress") },
          { text: t("ui.projects.col.actions"), hidden: true },
        ]),
        el("tbody", {}, ...rows),
      ),
    ),
    ...(offers.length === 0
      ? []
      : [
          el("h3", { class: "types-subtitle", id: "types-can-add", text: t("ui.project.types.can_add") }),
          el("p", { class: "muted types-note", text: t("ui.project.types.can_add_hint") }),
          el("ul", { class: "type-offers", "aria-labelledby": "types-can-add" }, ...offers),
        ]),
  );
}

/**
 * Build the row of a task in the summary.
 * @param {Object} task - the task as the API gave it.
 * @param {string} projectId - the project.
 * @returns {HTMLElement} the `<tr>`.
 */
function taskRow(task, projectId) {
  const work = labelableImages(task.images, task.references ?? 0);
  const show = () => {
    requestTask(projectId, task.id);
    window.location.hash = sectionHref("data");
  };
  return el(
    "tr",
    {},
    el("th", { scope: "row", class: "cell-name", text: task.name }),
    el("td", { class: "num", text: formatNumber(task.images) }),
    el("td", { class: "num", text: formatNumber(task.jobs) }),
    el(
      "td",
      { class: "cell-progress" },
      progressBar(task.labeled, work, task.name),
      el("span", { class: "progress-text", text: formatPercent(progressFraction(task.labeled, work)) }),
    ),
    el(
      "td",
      { class: "col-actions" },
      el(
        "div",
        { class: "task-actions" },
        el("button", { type: "button", class: "btn btn-ghost btn-sm", "aria-label": t("ui.tasks.open_named", { name: task.name }), text: t("ui.tasks.open"), onclick: show }),
        createMenu({
          label: t("ui.tasks.more_named", { name: task.name }),
          items: [{ label: t("ui.project.tasks.label"), icon: "tag", onSelect: () => labelJob(task.id, null) }],
        }),
      ),
    ),
  );
}

/**
 * Draw the tasks of the project as a small table with how much of each is labeled.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the section needs.
 * @param {Array<Object>} data.tasks - the tasks as the API gave them.
 * @param {string} data.projectId - the project.
 */
function drawTasks(host, { tasks, projectId }) {
  host.hidden = false;
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.tasks.title") }), el("span", { class: "count", text: formatNumber(tasks.length) })),
    el("p", { class: "muted", text: t("ui.tasks.what") }),
    tasks.length === 0
      ? el("p", { class: "muted", text: t("ui.tasks.none") })
      : el(
          "div",
          { class: "table-frame table-scroll" },
          el(
            "table",
            { class: "table tasks-table", "aria-label": t("ui.tasks.title") },
            tableHead([
              { text: t("ui.project.col.task") },
              { text: t("ui.projects.col.images"), num: true },
              { text: t("ui.project.col.jobs"), num: true },
              { text: t("ui.project.col.progress") },
              { text: t("ui.projects.col.actions"), hidden: true },
            ]),
            el("tbody", {}, ...tasks.map((task) => taskRow(task, projectId))),
          ),
        ),
  );
}

/**
 * Draw the classes of the type worked on with the images each one has; the list is edited in Settings.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the section needs.
 * @param {Array<{id: string, name: string, color: string}>} data.classes - the classes.
 * @param {Object<string, number>} data.counts - images per class id.
 */
function drawClasses(host, { classes, counts }) {
  host.hidden = false;
  host.replaceChildren(
    el(
      "div",
      { class: "section-head" },
      el("h2", { class: "section-title", text: t("ui.project.classes.title") }),
      el("span", { class: "count", text: formatNumber(classes.length) }),
      el("a", { class: "btn btn-link section-head-end", href: sectionHref("settings") }, t("ui.project.manage_classes")),
    ),
    classes.length === 0
      ? el("p", { class: "muted", text: t("ui.project.classes.empty_overview") })
      : el(
          "ul",
          { class: "class-summary-list", "aria-label": t("ui.project.classes.title") },
          ...classes.map((item) =>
            el("li", {}, classSwatch(item), el("span", { class: "class-summary-name", text: item.name }), el("span", { class: "num", text: formatNumber(counts[item.id] ?? 0) })),
          ),
        ),
  );
}

/**
 * Add a type to a project and tell the page.
 * @param {string} projectId - the project.
 * @param {string} type - the type id.
 * @param {Function} onTypeAdded - called when the type was added.
 */
async function addType(projectId, type, onTypeAdded) {
  try {
    await api(`/api/projects/${projectId}/types`, { method: "POST", body: { type }, quiet: true });
    onTypeAdded();
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (error.code === "type_exists") {
      onTypeAdded();  // another click or tab already added it: the page only has to show it
      return;
    }
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Read the versions learned for the type and which one is current. A failure here leaves the next step as it is
 * without versions; it does not hide the rest of the page.
 * @param {Object} project - the project with its `type`.
 * @returns {Promise<{models: Array<Object>, current: number|null}>} the version cards and the current number.
 */
async function readVersions(project) {
  try {
    const info = await api(`${typePath(project.id, project.type)}/models`, { quiet: true });  // the cards and the current number
    return { models: info.models ?? [], current: info.current ?? null };
  } catch {
    return { models: [], current: null };
  }
}

/**
 * Find the newest version of the type.
 * @param {{models: Object[]}} versions - the versions of the type.
 * @returns {Object|null} the card with the highest number, null when there is none.
 */
function newestVersion({ models }) {
  return models.reduce((best, card) => (best === null || card.number > best.number ? card : best), null);
}

/**
 * Tell whether the current version has a measure.
 * @param {{models: Object[], current: number|null}} versions - the versions of the type and the current number.
 * @returns {boolean} false when the current version ended without a measure (true when none is current).
 */
function versionMeasured({ models, current }) {
  const card = models.find((model) => model.number === current);
  return card === undefined || measureStatus(card.measure) === "measured";
}

/**
 * Fill the parts of the project pages.
 * @param {Object} places - where each part goes.
 * @param {HTMLElement} places.nextStep - the next-step band.
 * @param {HTMLElement} places.metrics - the numbers.
 * @param {HTMLElement} places.types - the types section.
 * @param {HTMLElement} places.tasks - the tasks section.
 * @param {HTMLElement} places.classes - the classes summary.
 * @param {HTMLElement} [places.labels] - the card "Labels" (person versus suggestion).
 * @param {HTMLElement} [places.progress] - the card "Progress" (the goal per class).
 * @param {Object} project - the project with `typeList`, `type` and `classes` (see `withTypes`).
 * @param {Object} hooks - what the page does for the buttons.
 * @param {Function} hooks.onAddClasses - focus the field to add a class.
 * @param {Function} hooks.onTypeAdded - called after a type was added to the project or changed (the page reads it
 *   again).
 * @returns {Promise<void>} resolves when the parts are drawn (a failure to read is shown as a toast).
 */
export async function mountProjectSummary({ nextStep, metrics, labels, progress, types, tasks, classes }, project, { onAddClasses, onTypeAdded }) {
  let list = [];
  let catalogue = [];
  let summary = { per_class: {}, reference: { total: 0 } };
  let versions = { models: [], current: null };
  let marks = null;
  let likelyBoxes = null;
  let goalInfo = { goal: 10, pace: null };
  try {
    [{ tasks: list }, catalogue, summary, versions, marks, goalInfo, likelyBoxes] = await Promise.all([
      api(`/api/projects/${project.id}/tasks?type=${encodeURIComponent(project.type)}`, { quiet: true }),
      loadCatalogue().catch(() => []),
      api(`${typePath(project.id, project.type)}/labels/summary`, { quiet: true }),
      readVersions(project),
      readMarks(project.id, project.type).catch(() => null),
      readGoal(project),
      readLikelyBoxes(project),
    ]);
  } catch (error) {
    report(error);
  }
  const counts = summary.per_class;
  const references = summary.reference.total;
  const images = list.reduce((sum, task) => sum + task.images, 0);
  const current = project.typeList.find((item) => item.id === project.type);
  // a type of boxes also counts the images marked complete (they teach what is background)
  const complete = BOX_TYPES.has(project.type) ? (summary.complete ?? 0) : null;
  const waiting = BOX_TYPES.has(project.type) ? null : (summary.suggestions ?? null);  // what the card "Labels" counts
  const numbers = { classes: project.classes.length, images, labeled: current?.labeled ?? 0, references, tasks: list.length, complete, toReview: waiting?.to_review ?? 0, toLabel: waiting?.to_label ?? 0, versions: versions.models.length, firstVersion: versions.models[0]?.number, hasCurrent: versions.current !== null, measured: versionMeasured(versions) };
  drawNextStep(nextStep, { counts: numbers, kind: BOX_TYPES.has(project.type) ? "boxes" : SHAPE_TYPES.has(project.type) ? "shapes" : "", projectId: project.id, newest: newestVersion(versions), onAddClasses });
  drawMetrics(metrics, numbers);
  if (labels) {
    drawLabels(labels, waiting, project.id, markRows(marks, project, labelsRow), likelyBoxes);
  }
  if (progress) {
    const unlabeled = Math.max(0, labelableImages(images, references) - numbers.labeled);
    drawGoalCard(progress, { project, classes: project.classes, counts, unlabeled, ...goalInfo });
  }
  drawTypes(types, {
    project,
    images: labelableImages(images, references),
    catalogue,
    onAdd: (type) => addType(project.id, type, onTypeAdded),
    onChange: (type) => changeTypeDialog(project, type, onTypeAdded),
  });
  drawTasks(tasks, { tasks: list, projectId: project.id });
  if (progress && project.classes.length > 0) {
    classes.hidden = true;  // the card "Progress" lists the classes
    classes.replaceChildren();
  } else {
    drawClasses(classes, { classes: project.classes, counts });
  }
}
