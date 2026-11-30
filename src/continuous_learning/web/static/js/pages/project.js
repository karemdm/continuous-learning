/**
 * The pages of one project that are about the project itself. Overview (`#/p/<id>/overview`) shows the name and
 * description, the next step with the buttons to open Data and Label, and the tasks with their progress. Settings
 * (`#/p/<id>/settings`) shows the annotation types, the panel to manage the classes of the type worked on, and the
 * edit and delete actions (Delete is a quiet item of a menu, not a button of its own).
 *
 * The markup is `<template id="view-project">` in `index.html` (the `data-section` of the page picks the panels
 * that show); this module fills it.
 * @module pages/project
 */

import { mountClassPanel } from "../components/class-panel.js";
import { createMenu } from "../components/menu.js";
import { deleteProjectDialog, editProjectDialog } from "../components/project-dialogs.js";
import { mountProjectSummary } from "../components/project-summary.js";
import { api, errorText } from "../shell/api.js";
import { setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { formatDate } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { projectHref } from "../shell/routes.js";
import { withTypes } from "../shell/types.js";

/**
 * Fill the page with a project.
 * @param {HTMLElement} root - the page.
 * @param {Object} project - the project with its types (see `withTypes`).
 */
function fillHeader(root, project) {
  root.querySelector("#project-title").textContent = project.name;
  const description = root.querySelector("#project-description");
  description.textContent = project.description || t("ui.project.no_description");
  description.classList.toggle("muted", !project.description);
  root.querySelector("#project-chips").replaceChildren(
    ...project.typeList.map((type) => el("span", { class: "chip chip-task", text: t(`ui.type.${type.id}.chip`) })),
  );
  root.querySelector("#project-dates").textContent = `${t("ui.project.created", { date: formatDate(project.created) })} · ${t("ui.project.updated", { date: formatDate(project.updated) })}`;
}

/**
 * Show a page of the project named by the address.
 * @param {HTMLElement} root - the element that holds the cloned `view-project` template.
 * @param {string} id - the project id taken from the address.
 * @param {string} section - "overview" or "settings".
 * @returns {Promise<void>} resolves when the page shows the project (or the reason it cannot).
 */
export async function showProject(root, id, section) {
  root.dataset.section = section;
  let project;
  try {
    project = await withTypes(await api(`/api/projects/${id}`, { quiet: true }));
    if (!root.isConnected) {
      return;  // the person already went elsewhere
    }
  } catch (error) {
    root.querySelector("#project-title").textContent = t("ui.project.not_found");
    root.querySelector("#project-error-text").textContent = errorText(error);
    root.querySelector("#project-error").hidden = false;
    return;
  }
  const q = (selector) => root.querySelector(selector);
  q("#project-hero").hidden = false;

  /**
   * Read the counts again and draw the next step, the types and the tasks.
   * @returns {Promise<void>} resolves when they are drawn.
   */
  async function showSummary() {
    project = await withTypes(project);
    await mountProjectSummary(
      { nextStep: q("#next-step"), types: q("#project-types"), tasks: q("#project-tasks") },
      project,
      {
        onAddClasses: () => {
          if (section !== "settings") {
            window.location.hash = projectHref(project.id, "settings");  // the classes are managed in Settings
            return;
          }
          const field = q("#class-name");
          field.scrollIntoView({ block: "center" });
          field.focus();
        },
        onTypeAdded: async () => {
          project = await withTypes(project);
          draw();
        },
      },
    );
  }

  /**
   * Draw everything that depends on the annotation type in use: the classes panel (Settings) and the next step,
   * the types and the tasks.
   */
  function draw() {
    fillHeader(root, project);
    if (section === "settings") {
      const panel = q("#class-panel");
      panel.hidden = false;
      mountClassPanel(panel, project, () => showSummary());
    }
    showSummary();
  }

  setCurrentProject(project);
  draw();
  q("#project-edit").addEventListener("click", () =>
    editProjectDialog(project, "name", async (saved) => {
      project = await withTypes(saved);
      setCurrentProject(saved);
      fillHeader(root, project);
    }),
  );
  q("#project-more").append(
    createMenu({
      label: t("ui.project.more"),
      items: [
        {
          label: t("ui.project.menu.delete"),
          icon: "trash",
          danger: true,
          onSelect: () =>
            deleteProjectDialog(project, () => {
              setCurrentProject(null);
              window.location.hash = "#/projects";
            }),
        },
      ],
    }),
  );
}
