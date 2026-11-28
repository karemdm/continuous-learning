/**
 * The current project: the one the person opened last. The rail (and the top bar on phones) shows it on every
 * area, and the Data and Label placeholders say which project they will work on. Only the id is remembered in
 * the browser; the name is read again from the API, so a rename is never stale.
 * @module shell/current-project
 */

import { api } from "./api.js";
import { el } from "./dom.js";
import { t } from "./i18n.js";
import { readSetting, writeSetting } from "./store.js";

const STORAGE_KEY = "project";
const ID_PATTERN = /^p\d+$/;

/** @type {{id: string, name: string}|null} */
let current = null;

/**
 * Give the current project.
 * @returns {{id: string, name: string}|null} its id and name, or null when none is chosen.
 */
export function currentProject() {
  return current;
}

/**
 * Fill every `[data-current-project]` element (rail and top bar) from the current project.
 */
export function renderCurrentProject() {
  for (const holder of document.querySelectorAll("[data-current-project]")) {
    holder.hidden = current === null;
    if (current === null) {
      holder.replaceChildren();
      continue;
    }
    const link = el(
      "a",
      { class: "current-project-link", href: `#/projects/${current.id}`, title: current.name },
      el("span", { class: "current-project-dot", "aria-hidden": "true", text: [...current.name][0].toUpperCase() }),
      el(
        "span",
        { class: "current-project-text" },
        el("span", { class: "current-project-label", text: t("ui.project.current") }),
        el("strong", { class: "current-project-name", text: current.name }),
      ),
    );
    holder.replaceChildren(link);
  }
}

/**
 * Choose the current project (or none) and show it. Sends `cl:project` on `document`.
 * @param {{id: string, name: string}|null} project - the project, or null to clear.
 */
export function setCurrentProject(project) {
  current = project === null ? null : { id: project.id, name: project.name };
  writeSetting(STORAGE_KEY, current === null ? "" : current.id);
  renderCurrentProject();
  document.dispatchEvent(new CustomEvent("cl:project"));
}

/**
 * At start, find again the project remembered by the browser; forget it if it no longer exists.
 * @returns {Promise<void>} resolves when the rail shows the project (or nothing).
 */
export async function restoreCurrentProject() {
  const id = readSetting(STORAGE_KEY, "");
  if (!ID_PATTERN.test(id ?? "")) {
    return;
  }
  try {
    setCurrentProject(await api(`/api/projects/${id}`, { quiet: true }));
  } catch (error) {
    if (error.status === 404) {
      setCurrentProject(null);
    }
  }
}

/**
 * Fill the note of a placeholder area: which project it works on, with a link to it, or where to choose one.
 * @param {HTMLElement} holder - the element to fill.
 */
export function renderProjectNote(holder) {
  if (current === null) {
    holder.replaceChildren(
      el("p", { class: "muted", text: t("ui.soon.no_project") }),
      el("a", { class: "btn btn-secondary", href: "#/projects", text: t("ui.soon.go_projects") }),
    );
    return;
  }
  holder.replaceChildren(
    el("p", { text: t("ui.soon.project", { name: current.name }) }),
    el("a", { class: "btn btn-secondary", href: `#/projects/${current.id}`, text: t("ui.soon.open_project") }),
  );
}
