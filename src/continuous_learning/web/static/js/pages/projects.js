/**
 * The Projects page: the list of projects as cards, the empty state with the three first steps, the
 * damaged folders in a small warning, and the dialogs to create, rename, describe and delete.
 *
 * The page markup is `<template id="view-projects">` in `index.html` (texts translated by `data-i18n`); this
 * module fills the parts that depend on the data.
 * @module pages/projects
 */

import { projectCard } from "../components/project-card.js";
import { deleteProjectDialog, editProjectDialog, newProjectDialog } from "../components/project-dialogs.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { withTypes } from "../shell/types.js";
import { projectHref } from "../shell/routes.js";

/** Text of each reason a folder of the workspace is not a project (codes of the API). */
const DAMAGED_REASONS = {
  damaged_file: "ui.projects.damaged.damaged_file",
  unsupported_format_version: "ui.projects.damaged.unsupported_format_version",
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
 * Fill the page with a listing.
 * @param {HTMLElement} root - the page.
 * @param {{projects: Array<Object>, damaged: Array<{id: string, code: string}>}} listing - the answer of the API.
 * @param {Object} actions - what the buttons of a card do (see `projectCard`).
 * @param {string|null} highlight - the id of the card to show as new, or null.
 */
function render(root, listing, actions, highlight) {
  const { projects, damaged } = listing;
  root.querySelector("#projects-loading").hidden = true;
  root.querySelector("#projects-error").hidden = true;
  root.querySelector("#projects-count").textContent = t("ui.projects.count", { count: projects.length });
  root.querySelector("#new-project").hidden = projects.length === 0;
  root.querySelector("#onboarding").hidden = projects.length > 0;

  const grid = root.querySelector("#project-grid");
  grid.replaceChildren(...[...projects].reverse().map((project) => projectCard(project, actions)));

  const section = root.querySelector("#damaged");
  section.hidden = damaged.length === 0;
  root.querySelector("#damaged-list").replaceChildren(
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

  const card = highlight ? grid.querySelector(`[data-project="${highlight}"]`) : null;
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
  /**
   * Read the list and draw it.
   * @param {string|null} highlight - the id of the card to highlight.
   */
  async function refresh(highlight) {
    try {
      const listing = await api("/api/projects", { quiet: true });
      render(root, { ...listing, projects: await Promise.all(listing.projects.map(withTypes)) }, actions, highlight);
    } catch (error) {
      root.querySelector("#projects-loading").hidden = true;
      root.querySelector("#projects-error").hidden = false;
      root.querySelector("#projects-error-text").textContent = errorText(error);
    }
  }

  const actions = {
    open: (project) => openProject(project.id),
    rename: (project) => editProjectDialog(project, "name", (saved) => refresh(saved.id)),
    describe: (project) => editProjectDialog(project, "description", (saved) => refresh(saved.id)),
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
      refresh(project.id);
    });

  root.querySelector("#new-project").addEventListener("click", create);
  root.querySelector("#onboarding-create").addEventListener("click", create);
  root.querySelector("#projects-retry").addEventListener("click", () => refresh(null));
  await refresh(null);
}
