/**
 * The page of one project (`#/projects/<id>`): its name and description (editable), the annotation types, the next
 * step with the buttons to open Data and Label, the tasks with their progress, and the panel to manage the
 * classes of the type worked on. Opening it makes the project the current one in the rail. Delete is a quiet item
 * of a menu, not a button of its own.
 *
 * The markup is `<template id="view-project">` in `index.html`; this module fills it.
 * @module pages/project
 */

import { mountClassPanel } from "../components/class-panel.js";
import { createMenu } from "../components/menu.js";
import { deleteProjectDialog, editProjectDialog } from "../components/project-dialogs.js";
import { mountProjectSummary } from "../components/project-summary.js";
import { createTypeSwitcher } from "../components/type-switcher.js";
import { api, errorText } from "../shell/api.js";
import { setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { formatDate } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { withTypes } from "../shell/types.js";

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
 * @param {Object} project - the project with its types (see `withTypes`).
 */
function fillHeader(root, project) {
  root.dataset.title = project.name;
  document.title = t("ui.page_title", { area: project.name });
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
 * Show the project named by the address.
 * @param {HTMLElement} root - the element that holds the cloned `view-project` template.
 * @param {string} id - the project id taken from the address.
 * @returns {Promise<void>} resolves when the page shows the project (or the reason it cannot).
 */
export async function showProject(root, id) {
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
  const stripe = q("#hero-stripe");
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
   * Draw everything that depends on the annotation type in use: the stripe, the type switcher, the classes
   * panel, and (below) the next step with the types and the tasks.
   */
  function draw() {
    fillHeader(root, project);
    paintStripe(stripe, project.classes);
    q("#project-type").replaceChildren(
      createTypeSwitcher({
        projectId: project.id,
        types: project.typeList,
        current: project.type,
        onChange: async () => {
          project = await withTypes(project);
          draw();
        },
      }),
    );
    const panel = q("#class-panel");
    panel.hidden = false;
    mountClassPanel(panel, project, (classes) => {
      paintStripe(stripe, classes);
      showSummary();
    });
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
