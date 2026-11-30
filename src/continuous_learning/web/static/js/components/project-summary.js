/**
 * What the project pages say about the work. Overview: the next step (one band with the buttons to open Data and
 * Label), four numbers, the tasks with how much of each is labeled and the classes with their images. Settings: the
 * annotation types of the project with their counts.
 *
 * The next step is a fixed rule over three numbers (classes, images, labeled images of the type worked on): no
 * classes, no images, nothing labeled, some labeled, all labeled. It never needs the server to decide, so the page
 * answers at once. Only the types that exist can be added to a project; the ones that arrive later are not listed.
 * @module components/project-summary
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { requestTask } from "../shell/image-filter.js";
import { showToast } from "../shell/toast.js";
import { loadCatalogue, typePath } from "../shell/types.js";
import { classSwatch } from "./class-chip.js";
import { labelJob, progressBar } from "./task-list.js";
import { sectionHref } from "../shell/current-project.js";

/**
 * Choose the next step of a project.
 * @param {Object} counts - the numbers the rule needs.
 * @param {number} counts.classes - classes of the type worked on.
 * @param {number} counts.images - images of the project.
 * @param {number} counts.labeled - images with a label in that type.
 * @returns {"classes"|"images"|"label"|"keep"|"done"} no classes yet, no images yet, nothing labeled yet, some
 *   labeled, or every image labeled.
 */
export function pickNextStep({ classes, images, labeled }) {
  if (classes === 0) {
    return "classes";
  }
  if (images === 0) {
    return "images";
  }
  if (labeled === 0) {
    return "label";
  }
  return labeled < images ? "keep" : "done";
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

/**
 * Draw the next step: a band with the title, one sentence and the buttons.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the band needs.
 * @param {Object} data.counts - the numbers (see `pickNextStep`).
 * @param {Function} data.onAddClasses - called when "Add classes" is pressed.
 */
function drawNextStep(host, { counts, onAddClasses }) {
  const step = pickNextStep(counts);
  const left = counts.images - counts.labeled;
  const text = t(`ui.next.${step}.text`, {
    count: counts.images,
    labeled: formatNumber(counts.labeled),
    total: formatNumber(counts.images),
    left: formatNumber(left),
    percent: formatPercent(counts.images ? counts.labeled / counts.images : 0),
  });
  const data = el("a", { class: step === "images" ? "btn btn-primary" : "btn btn-secondary", href: sectionHref("data") }, icon("upload"), t("ui.next.open_data"));
  const label = el("a", { class: ["label", "keep"].includes(step) ? "btn btn-primary" : "btn btn-secondary", href: sectionHref("label") }, icon("tag"), t("ui.next.open_label"));
  const classes = step === "classes" ? el("button", { type: "button", class: "btn btn-primary", onclick: onAddClasses }, icon("plus"), t("ui.next.add_classes")) : null;
  host.hidden = false;
  host.replaceChildren(
    el(
      "div",
      { class: "next-step-text" },
      el("h2", { class: "section-title", id: "next-step-title", text: `${t("ui.next.title")}: ${t(`ui.next.${step}.title`)}` }),
      el("p", { text }),
    ),
    el("div", { class: "next-step-actions" }, classes, data, label),
  );
  host.setAttribute("aria-labelledby", "next-step-title");
}

/**
 * Draw the four numbers of the project.
 * @param {HTMLElement} host - the `dl` to fill.
 * @param {Object} counts - `images`, `labeled`, `classes` and `tasks`.
 */
function drawMetrics(host, counts) {
  host.hidden = false;
  host.replaceChildren(
    metric(t("ui.next.stat.images"), formatNumber(counts.images)),
    metric(
      t("ui.next.stat.labeled"),
      `${formatNumber(counts.labeled)} / ${formatNumber(counts.images)}`,
      progressBar(counts.labeled, counts.images),
    ),
    metric(t("ui.next.stat.classes"), formatNumber(counts.classes)),
    metric(t("ui.next.stat.tasks"), formatNumber(counts.tasks)),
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
 * Draw the annotation types of the project and the ones that can be added.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the section needs.
 * @param {Object} data.project - the project with its `typeList` and `type`.
 * @param {number} data.images - the images of the project.
 * @param {Array<{id: string, available: boolean}>} data.catalogue - every type the application knows.
 * @param {Function} data.onAdd - called with a type id to add it to the project.
 */
function drawTypes(host, { project, images, catalogue, onAdd }) {
  const own = new Set(project.typeList.map((item) => item.id));
  const rows = project.typeList.map((item) =>
    el(
      "tr",
      {},
      el("th", { scope: "row", text: t(`ui.type.${item.id}.chip`) }),
      el("td", { class: "num", text: formatNumber(item.classes.length) }),
      el("td", { class: "num", text: `${formatNumber(item.labeled)} · ${formatPercent(images ? item.labeled / images : 0)}` }),
      el("td", {}, progressBar(item.labeled, images)),
      el("td", { class: "col-actions" }),
    ),
  );
  const addable = catalogue
    .filter((item) => item.available && !own.has(item.id))
    .map((item) =>
      el(
        "tr",
        {},
        el("th", { scope: "row", text: t(`ui.type.${item.id}.chip`) }),
        el("td", { colspan: "3", class: "muted", text: t(`ui.type.${item.id}.hint`) }),
        el("td", { class: "col-actions" }, el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: () => onAdd(item.id) }, icon("plus"), t("ui.project.types.add"))),
      ),
    );
  host.hidden = false;
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.project.types.title") })),
    el(
      "div",
      { class: "table-frame table-scroll" },
      el(
        "table",
        { class: "table", "aria-label": t("ui.project.types.title") },
        tableHead([
          { text: t("ui.projects.col.type") },
          { text: t("ui.projects.col.classes"), num: true },
          { text: t("ui.projects.col.labeled"), num: true },
          { text: t("ui.project.col.progress") },
          { text: t("ui.projects.col.actions"), hidden: true },
        ]),
        el("tbody", {}, ...rows, ...addable),
      ),
    ),
  );
}

/**
 * Build the row of a task in the summary.
 * @param {Object} task - the task as the API gave it.
 * @param {string} projectId - the project.
 * @returns {HTMLElement} the `<tr>`.
 */
function taskRow(task, projectId) {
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
      progressBar(task.labeled, task.images),
      el("span", { class: "progress-text", text: formatPercent(task.images ? task.labeled / task.images : 0) }),
    ),
    el(
      "td",
      { class: "col-actions" },
      el("button", { type: "button", class: "btn btn-ghost btn-sm", "aria-label": t("ui.tasks.show_named", { name: task.name }), text: t("ui.tasks.show"), onclick: show }),
      el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-label": t("ui.project.tasks.label_named", { name: task.name }), text: t("ui.project.tasks.label"), onclick: () => labelJob(task.id, null) }),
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
    tasks.length === 0
      ? el("p", { class: "muted", text: t("ui.tasks.none") })
      : el(
          "div",
          { class: "table-frame table-scroll" },
          el(
            "table",
            { class: "table", "aria-label": t("ui.tasks.title") },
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
      el("a", { class: "btn btn-ghost btn-sm section-head-end", href: sectionHref("settings") }, t("ui.project.manage_classes")),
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
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Fill the parts of the project pages.
 * @param {Object} places - where each part goes.
 * @param {HTMLElement} places.nextStep - the next-step band.
 * @param {HTMLElement} places.metrics - the numbers.
 * @param {HTMLElement} places.types - the types section.
 * @param {HTMLElement} places.tasks - the tasks section.
 * @param {HTMLElement} places.classes - the classes summary.
 * @param {Object} project - the project with `typeList`, `type` and `classes` (see `withTypes`).
 * @param {Object} hooks - what the page does for the buttons.
 * @param {Function} hooks.onAddClasses - focus the field to add a class.
 * @param {Function} hooks.onTypeAdded - called after a type was added to the project (the page reads it again).
 * @returns {Promise<void>} resolves when the parts are drawn (a failure to read is shown as a toast).
 */
export async function mountProjectSummary({ nextStep, metrics, types, tasks, classes }, project, { onAddClasses, onTypeAdded }) {
  let list = [];
  let catalogue = [];
  let counts = {};
  try {
    [{ tasks: list }, catalogue, { per_class: counts }] = await Promise.all([
      api(`/api/projects/${project.id}/tasks?type=${encodeURIComponent(project.type)}`, { quiet: true }),
      loadCatalogue().catch(() => []),
      api(`${typePath(project.id, project.type)}/labels/summary`, { quiet: true }),
    ]);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
  }
  const images = list.reduce((sum, task) => sum + task.images, 0);
  const current = project.typeList.find((item) => item.id === project.type);
  const numbers = { classes: project.classes.length, images, labeled: current?.labeled ?? 0, tasks: list.length };
  drawNextStep(nextStep, { counts: numbers, onAddClasses });
  drawMetrics(metrics, numbers);
  drawTypes(types, { project, images, catalogue, onAdd: (type) => addType(project.id, type, onTypeAdded) });
  drawTasks(tasks, { tasks: list, projectId: project.id });
  drawClasses(classes, { classes: project.classes, counts });
}
