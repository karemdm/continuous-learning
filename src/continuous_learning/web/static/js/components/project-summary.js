/**
 * What the project page says about the work: the next step (one card, with the buttons to open Data and Label), the
 * annotation types of the project with their counts, and the tasks with how much of each is labeled.
 *
 * The next step is a fixed rule over three numbers (classes, images, labeled images of the type worked on): no
 * classes, no images, nothing labeled, some labeled, all labeled. It never needs the server to decide, so the page
 * answers at once. Only classification can be added to a project now: the other types are listed as arriving
 * later, so the page shows what a project will be able to do without offering what does not exist yet.
 * @module components/project-summary
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { requestTask } from "../shell/image-filter.js";
import { showToast } from "../shell/toast.js";
import { loadCatalogue } from "../shell/types.js";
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
 * Build one number of the strip under the next step.
 * @param {string} value - the number, already formatted.
 * @param {string} label - what it counts.
 * @returns {HTMLElement} the item.
 */
function stat(value, label) {
  return el("div", { class: "stat" }, el("dt", { class: "stat-label", text: label }), el("dd", { class: "stat-value", text: value }));
}

/**
 * Draw the next-step card.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the card needs.
 * @param {Object} data.counts - the numbers (see `pickNextStep`) plus `tasks`.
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
  const data = el("a", { class: step === "images" ? "btn btn-primary btn-lg" : "btn btn-secondary btn-lg", href: sectionHref("data") }, icon("upload"), t("ui.next.open_data"));
  const label = el("a", { class: ["label", "keep"].includes(step) ? "btn btn-primary btn-lg" : "btn btn-secondary btn-lg", href: sectionHref("label") }, icon("tag"), t("ui.next.open_label"));
  const classes = step === "classes" ? el("button", { type: "button", class: "btn btn-primary btn-lg", onclick: onAddClasses }, icon("plus"), t("ui.next.add_classes")) : null;
  host.hidden = false;
  host.replaceChildren(
    el(
      "div",
      { class: "next-step-text" },
      el("p", { class: "next-step-kicker", text: t("ui.next.title") }),
      el("h2", { class: "panel-title", id: "next-step-title", text: t(`ui.next.${step}.title`) }),
      el("p", { class: "prose", text }),
      el("dl", { class: "stats" }, stat(formatNumber(counts.images), t("ui.next.stat.images")), stat(formatNumber(counts.tasks), t("ui.next.stat.tasks")), stat(`${formatNumber(counts.labeled)} / ${formatNumber(counts.images)}`, t("ui.next.stat.labeled"))),
    ),
    el("div", { class: "next-step-actions" }, classes, data, label),
  );
  host.setAttribute("aria-labelledby", "next-step-title");
}

/**
 * Draw the annotation types of the project and the ones that are not in it.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the panel needs.
 * @param {Object} data.project - the project with its `typeList`, `type` and the images count in `images`.
 * @param {Array<{id: string, available: boolean}>} data.catalogue - every type the application knows.
 * @param {Function} data.onAdd - called with a type id to add it to the project.
 */
function drawTypes(host, { project, images, catalogue, onAdd }) {
  const own = new Set(project.typeList.map((item) => item.id));
  const rows = project.typeList.map((item) =>
    el(
      "li",
      { class: `type-row${item.id === project.type ? " is-current" : ""}` },
      el("strong", { class: "type-row-name", text: t(`ui.type.${item.id}.chip`) }),
      el("span", { class: "muted", text: t("ui.project.types.classes", { count: item.classes.length }) }),
      progressBar(item.labeled, images),
      el("span", { class: "type-row-count", text: t("ui.tasks.progress", { labeled: formatNumber(item.labeled), total: formatNumber(images), percent: formatPercent(images ? item.labeled / images : 0) }) }),
    ),
  );
  const missing = catalogue.filter((item) => !own.has(item.id));
  const addable = missing.filter((item) => item.available).map((item) =>
    el(
      "li",
      { class: "type-row is-other" },
      el("strong", { class: "type-row-name", text: t(`ui.type.${item.id}.chip`) }),
      el("button", { type: "button", class: "btn btn-secondary", onclick: () => onAdd(item.id) }, icon("plus"), t("ui.project.types.add")),
    ),
  );
  const later = missing.filter((item) => !item.available);
  host.hidden = false;
  host.replaceChildren(
    el("div", { class: "panel-head" }, el("h2", { class: "panel-title", text: t("ui.project.types.title") })),
    el("ul", { class: "type-rows", "aria-label": t("ui.project.types.title") }, ...rows, ...addable),
    later.length === 0
      ? null
      : el(
          "div",
          { class: "type-later" },
          el("span", { class: "muted", text: t("ui.type.soon") }),
          ...later.map((item) => el("span", { class: "chip chip-later", text: t(`ui.type.${item.id}.chip`) })),
        ),
  );
}

/**
 * Draw the tasks of the project with how much of each is labeled.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the panel needs.
 * @param {Array<Object>} data.tasks - the tasks as the API gave them.
 * @param {string} data.projectId - the project.
 */
function drawTasks(host, { tasks, projectId }) {
  const rows = tasks.map((task) =>
    el(
      "li",
      { class: "task-row" },
      el("strong", { class: "task-row-name", text: task.name }),
      el("span", { class: "muted", text: `${t("ui.tasks.images", { count: task.images })} · ${t("ui.tasks.jobs", { count: task.jobs })}` }),
      progressBar(task.labeled, task.images),
      el("span", { class: "task-row-count", text: t("ui.tasks.progress", { labeled: formatNumber(task.labeled), total: formatNumber(task.images), percent: formatPercent(task.images ? task.labeled / task.images : 0) }) }),
      el(
        "span",
        { class: "task-row-actions" },
        el("button", {
          type: "button",
          class: "btn btn-secondary btn-small",
          "aria-label": t("ui.tasks.show_named", { name: task.name }),
          text: t("ui.tasks.show"),
          onclick: () => {
            requestTask(projectId, task.id);
            window.location.hash = sectionHref("data");
          },
        }),
        el("button", { type: "button", class: "btn btn-primary btn-small", "aria-label": t("ui.project.tasks.label_named", { name: task.name }), text: t("ui.project.tasks.label"), onclick: () => labelJob(task.id, null) }),
      ),
    ),
  );
  host.hidden = false;
  host.replaceChildren(
    el("div", { class: "panel-head" }, el("h2", { class: "panel-title", text: t("ui.tasks.title") }), el("span", { class: "chip", text: formatNumber(tasks.length) })),
    tasks.length === 0
      ? el("p", { class: "muted", text: t("ui.tasks.none") })
      : el("ul", { class: "task-rows", "aria-label": t("ui.tasks.title") }, ...rows),
  );
}

/**
 * Fill the next step, the types and the tasks of the project page.
 * @param {Object} places - where each part goes.
 * @param {HTMLElement} places.nextStep - the next-step card.
 * @param {HTMLElement} places.types - the types panel.
 * @param {HTMLElement} places.tasks - the tasks panel.
 * @param {Object} project - the project with `typeList`, `type` and `classes` (see `withTypes`).
 * @param {Object} hooks - what the page does for the buttons.
 * @param {Function} hooks.onAddClasses - focus the field to add a class.
 * @param {Function} hooks.onTypeAdded - called after a type was added to the project (the page reads it again).
 * @returns {Promise<void>} resolves when the three parts are drawn (a failure to read is shown as a toast).
 */
export async function mountProjectSummary({ nextStep, types, tasks }, project, { onAddClasses, onTypeAdded }) {
  let list = [];
  let catalogue = [];
  try {
    [{ tasks: list }, catalogue] = await Promise.all([
      api(`/api/projects/${project.id}/tasks?type=${encodeURIComponent(project.type)}`, { quiet: true }),
      loadCatalogue().catch(() => []),
    ]);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
  }
  const images = list.reduce((sum, task) => sum + task.images, 0);
  const current = project.typeList.find((item) => item.id === project.type);
  drawNextStep(nextStep, { counts: { classes: project.classes.length, images, labeled: current?.labeled ?? 0, tasks: list.length }, onAddClasses });
  drawTypes(types, {
    project,
    images,
    catalogue,
    onAdd: async (id) => {
      try {
        await api(`/api/projects/${project.id}/types`, { method: "POST", body: { type: id }, quiet: true });
        onTypeAdded();
      } catch (error) {
        if (!(error instanceof ApiError)) {
          throw error;
        }
        showToast(errorText(error), { kind: "error" });
      }
    },
  });
  drawTasks(tasks, { tasks: list, projectId: project.id });
}
