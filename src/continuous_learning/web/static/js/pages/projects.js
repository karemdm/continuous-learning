/**
 * The Projects page: the list of projects as a table (or tiles, the choice is remembered) with a search and a
 * sort, the empty state with the three first steps, the damaged folders in a small warning, the dialogs to
 * create, rename, describe and delete, and the export and import of a whole project (`archive-panel.js`).
 *
 * The page markup is `<template id="view-projects">` in `index.html` (texts translated by `data-i18n`); this
 * module fills the parts that depend on the data.
 * @module pages/projects
 */

import { mountArchive } from "../components/archive-panel.js";
import { openExampleDialog } from "../components/example-dialog.js";
import { changeTypeDialog } from "../components/change-type-dialog.js";
import { projectCard, projectRow } from "../components/project-card.js";
import { deleteProjectDialog, editProjectDialog, newProjectDialog } from "../components/project-dialogs.js";
import { saveTemplateDialog } from "../components/template-dialogs.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { showToast } from "../shell/toast.js";
import { typePath, withTypes } from "../shell/types.js";
import { projectHref } from "../shell/routes.js";

/** Text of each reason a folder of the workspace is not a project (codes of the API). */
const DAMAGED_REASONS = {
  damaged_file: "ui.projects.damaged.damaged_file",
  unsupported_format_version: "ui.projects.damaged.unsupported_format_version",
};

/** The sorts of the list: each gives the order of two projects (newest, most images and A to Z first or first). */
const SORTS = {
  updated: (a, b) => b.updated.localeCompare(a.updated),
  name: (a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: "base", numeric: true }),
  images: (a, b) => (b.images ?? -1) - (a.images ?? -1),
};

/**
 * Tell whether the person asked the system for less motion.
 * @returns {boolean} true when animations should be skipped.
 */
function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Show the page of a project.
 * @param {string} id - the project id.
 */
function openProject(id) {
  window.location.hash = projectHref(id);
}

/**
 * Read how many images a project has.
 * @param {string} id - the project id.
 * @param {string} type - an annotation type the project has (the call fails for one it does not have).
 * @returns {Promise<number|null>} the total, or null when it cannot be read (the list still draws).
 */
async function imageTotal(id, type) {
  try {
    return (await api(`/api/projects/${id}/images?limit=1&type=${encodeURIComponent(type)}`, { quiet: true })).total;
  } catch (error) {
    return null;
  }
}

/**
 * Count the images of a type that are kept to measure the model: the list leaves them out of the share labeled, as
 * Overview, Data and Label do.
 * @param {string} id - the project id.
 * @param {string} type - an annotation type the project has.
 * @returns {Promise<number>} how many (0 when it cannot be read).
 */
async function referenceTotal(id, type) {
  try {
    return (await api(`${typePath(id, type)}/labels/summary`, { quiet: true })).reference?.total ?? 0;
  } catch (error) {
    return 0;
  }
}

/**
 * Read a project for the list: its types, the counts of its first (primary) type and how many images it has and how many of them are kept to measure.
 * The list always speaks of the first type, so the classes and the labeled count do not depend on the type last
 * chosen in a project.
 * @param {Object} project - the project as the API gave it.
 * @returns {Promise<Object>} the project with `typeList`, `type`, `classes` and `images`.
 */
async function listedProject(project) {
  const full = await withTypes(project);
  const primary = full.typeList[0];
  if (!primary) {
    return { ...full, images: null };
  }
  const [images, references] = await Promise.all([imageTotal(project.id, primary.id), referenceTotal(project.id, primary.id)]);
  return { ...full, type: primary.id, classes: primary.classes, images, references };
}

/**
 * Keep the projects whose name or description has the words of the search, in the chosen order.
 * @param {Array<Object>} projects - every project.
 * @param {string} query - what was typed.
 * @param {string} sort - a key of `SORTS`.
 * @returns {Array<Object>} the projects to show.
 */
function visibleProjects(projects, query, sort) {
  const words = query.toLocaleLowerCase().split(/\s+/).filter(Boolean);
  const shown = projects.filter((project) => {
    const text = `${project.name} ${project.description}`.toLocaleLowerCase();
    return words.every((word) => text.includes(word));
  });
  return shown.sort(SORTS[sort] ?? SORTS.updated);
}

/**
 * Fill the page with a listing.
 * @param {HTMLElement} root - the page.
 * @param {{projects: Array<Object>, damaged: Array<{id: string, code: string}>}} listing - the answer of the API.
 * @param {Object} actions - what the buttons of a row or a tile do (see `project-card.js`).
 * @param {string|null} highlight - the id of the project just renamed or described (shown as new), or null.
 */
function render(root, listing, actions, highlight) {
  const { projects, damaged } = listing;
  const q = (selector) => root.querySelector(selector);
  q("#projects-loading").hidden = true;
  q("#projects-error").hidden = true;
  q("#projects-count").textContent = t("ui.projects.count", { count: projects.length });
  q("#new-project").hidden = projects.length === 0;
  q("#example-project-top").hidden = projects.length === 0;
  q("#onboarding").hidden = projects.length > 0;
  q("#projects-toolbar").hidden = projects.length === 0;

  const view = readSetting("projects_view", "list") === "tiles" ? "tiles" : "list";
  const shown = visibleProjects(projects, q("#projects-search").value.trim(), q("#projects-sort").value);
  for (const button of root.querySelectorAll("#projects-view button")) {
    button.setAttribute("aria-pressed", String(button.dataset.view === view));
  }
  const noMatch = projects.length > 0 && shown.length === 0;
  q("#project-table-frame").hidden = view !== "list" || shown.length === 0;
  q("#project-grid").hidden = view !== "tiles" || shown.length === 0;
  q("#projects-no-match").hidden = !noMatch;
  q("#projects-no-match").textContent = noMatch ? t("ui.projects.no_match", { query: q("#projects-search").value.trim() }) : "";
  q("#project-rows").replaceChildren(...(view === "list" ? shown.map((project) => projectRow(project, actions)) : []));
  q("#project-grid").replaceChildren(...(view === "tiles" ? shown.map((project) => projectCard(project, actions)) : []));
  const sort = q("#projects-sort").value;
  for (const head of root.querySelectorAll("th[data-sort]")) {
    head.setAttribute("aria-sort", head.dataset.sort === sort ? (sort === "name" ? "ascending" : "descending") : "none");
  }

  const section = q("#damaged");
  section.hidden = damaged.length === 0;
  q("#damaged-list").replaceChildren(
    ...damaged.map((item) =>
      el(
        "li",
        {},
        el("code", { text: item.id }),
        ": ",
        el("span", { text: t(DAMAGED_REASONS[item.code] ?? "ui.projects.damaged.other") }),
      ),
    ),
  );

  const card = highlight ? root.querySelector(`[data-project="${highlight}"]`) : null;
  if (card) {
    card.classList.add("is-new");
    card.scrollIntoView({ block: "nearest", behavior: reducedMotion() ? "auto" : "smooth" });
    card.focus({ preventScroll: true });
  }
}

/**
 * Fill the Projects page (called when the page is shown, and again when the language changes).
 * @param {HTMLElement} root - the element that holds the cloned `view-projects` template.
 * @returns {Promise<void>} resolves when the list is shown (or the error is).
 */
export async function showProjects(root) {
  let loaded = null;
  /**
   * Read the list and draw it.
   * @param {string|null} highlight - the id of the card to highlight.
   */
  async function refresh(highlight) {
    try {
      const listing = await api("/api/projects", { quiet: true });
      const projects = await Promise.all(listing.projects.map(listedProject));
      loaded = { ...listing, projects };
      render(root, loaded, actions, highlight);
    } catch (error) {
      root.querySelector("#projects-loading").hidden = true;
      root.querySelector("#projects-error").hidden = false;
      root.querySelector("#projects-error-text").textContent = errorText(error);
    }
  }

  const archive = mountArchive(root, refresh);
  const actions = {
    open: (project) => openProject(project.id),
    exportArchive: (project) => archive.exportProject(project),
    saveTemplate: (project) => saveTemplateDialog(project),
    rename: (project) => editProjectDialog(project, "name", (saved) => refresh(saved.id)),
    describe: (project) => editProjectDialog(project, "description", (saved) => refresh(saved.id)),
    changeType: (project) => changeTypeDialog(project, project.type, () => refresh(project.id)),
    remove: (project) =>
      deleteProjectDialog(project, () => {
        if (currentProject()?.id === project.id) {
          setCurrentProject(null);
        }
        refresh(null);
      }),
  };
  const create = () =>
    newProjectDialog((project) => {
      showToast(t("ui.project.created_toast", { name: project.name }), { kind: "ok" });
      openProject(project.id);  // a new project is where the person goes next: its Overview says the first step
    });

  root.querySelector("#new-project").addEventListener("click", create);
  root.querySelector("#onboarding-create").addEventListener("click", create);
  const example = () => openExampleDialog(() => refresh(null));
  root.querySelector("#example-project-top").addEventListener("click", example);
  root.querySelector("#onboarding-example").addEventListener("click", example);
  const redraw = () => loaded && render(root, loaded, actions, null);
  root.querySelector("#projects-search").addEventListener("input", redraw);
  root.querySelector("#projects-sort").value = readSetting("projects_sort", "updated");
  root.querySelector("#projects-sort").addEventListener("change", (event) => {
    writeSetting("projects_sort", event.target.value);
    redraw();
  });
  for (const button of root.querySelectorAll("#projects-view button")) {
    button.addEventListener("click", () => {
      writeSetting("projects_view", button.dataset.view);
      redraw();
    });
  }
  root.querySelector("#projects-retry").addEventListener("click", () => refresh(null));
  await refresh(null);
}
