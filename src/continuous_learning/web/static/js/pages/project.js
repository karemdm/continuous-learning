/**
 * The page of one project (`#/projects/<id>`): its name and description (editable), the task, the dates
 * and the panel to manage its classes. Opening it makes the project the current one in the rail.
 *
 * The markup is `<template id="view-project">` in `index.html`; this module fills it.
 * @module pages/project
 */

import { mountClassPanel } from "../components/class-panel.js";
import { deleteProjectDialog, editProjectDialog } from "../components/project-dialogs.js";
import { api, errorText } from "../shell/api.js";
import { setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { formatDate } from "../shell/format.js";
import { t } from "../shell/i18n.js";

/**
 * Draw the colour stripe of the page header (one segment per class).
 * @param {HTMLElement} stripe - the stripe element.
 * @param {Array<{color: string}>} classes - the classes in order.
 */
function paintStripe(stripe, classes) {
  const segments = classes.length
    ? classes.map((item) => el("span", { class: "stripe-segment", style: `--c: ${item.color}` }))
    : [el("span", { class: "stripe-segment is-empty" })];
  stripe.replaceChildren(...segments);
}

/**
 * Fill the page with a project.
 * @param {HTMLElement} root - the page.
 * @param {Object} project - the project as the API gave it.
 */
function fillHeader(root, project) {
  root.dataset.title = project.name;
  document.title = t("ui.page_title", { area: project.name });
  root.querySelector("#project-title").textContent = project.name;
  const description = root.querySelector("#project-description");
  description.textContent = project.description || t("ui.project.no_description");
  description.classList.toggle("muted", !project.description);
  root.querySelector("#project-chips").replaceChildren(
    ...project.tasks.map((task) => el("span", { class: "chip chip-task", text: t(`ui.task.${task}.chip`) })),
  );
  root.querySelector("#project-dates").textContent = `${t("ui.project.created", { date: formatDate(project.created) })} · ${t("ui.project.updated", { date: formatDate(project.updated) })}`;
}

/**
 * Show the project named by the address.
 * @param {HTMLElement} root - the element that holds the cloned `view-project` template.
 * @param {string} id - the project id taken from the address.
 * @returns {Promise<void>} resolves when the page shows the project (or the reason it cannot).
 */
export async function showProject(root, id) {
  let project;
  try {
    project = await api(`/api/projects/${id}`, { quiet: true });
    if (!root.isConnected) {
      return;  // the person already went elsewhere
    }
  } catch (error) {
    root.querySelector("#project-title").textContent = t("ui.project.not_found");
    root.querySelector("#project-error-text").textContent = errorText(error);
    root.querySelector("#project-error").hidden = false;
    return;
  }
  setCurrentProject(project);
  const hero = root.querySelector("#project-hero");
  const stripe = root.querySelector("#hero-stripe");
  hero.hidden = false;
  fillHeader(root, project);
  paintStripe(stripe, project.classes);

  const edit = (focus) =>
    editProjectDialog(project, focus, (saved) => {
      project = saved;
      setCurrentProject(saved);
      fillHeader(root, saved);
    });
  root.querySelector("#project-edit").addEventListener("click", () => edit("name"));
  root.querySelector("#project-delete").addEventListener("click", () =>
    deleteProjectDialog(project, () => {
      setCurrentProject(null);
      window.location.hash = "#/projects";
    }),
  );

  const panel = root.querySelector("#class-panel");
  panel.hidden = false;
  mountClassPanel(panel, project, (classes) => paintStripe(stripe, classes));
}
