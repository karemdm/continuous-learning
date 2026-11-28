/**
 * The Data page (`#/data`): the images of the current project, with the import and the grid.
 *
 * With no current project it says so and lists the projects to pick (one click each), or links to Projects to
 * create the first one. The real work is in `components/data-library.js`.
 * @module pages/data
 */

import { mountLibrary } from "../components/data-library.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

const MAX_PICKS = 12;

/**
 * Show the prompt to pick a project.
 * @param {HTMLElement} root - the page.
 * @returns {Promise<void>} resolves when the prompt shows the projects (or that there are none).
 */
async function showPicker(root) {
  root.querySelector("#data-loading").hidden = true;
  root.querySelector("#data-picker").hidden = false;
  let projects = [];
  try {
    ({ projects } = await api("/api/projects", { quiet: true }));
  } catch (error) {
    root.querySelector("#data-error-text").textContent = errorText(error);
    root.querySelector("#data-error").hidden = false;
  }
  if (!root.isConnected) {
    return;
  }
  const picks = [...projects].reverse().slice(0, MAX_PICKS);
  root.querySelector("#data-picker-text").textContent = projects.length
    ? t("ui.data.pick.some")
    : t("ui.data.pick.none");
  root.querySelector("#data-picker-list").replaceChildren(
    ...picks.map((project) =>
      el("button", { type: "button", class: "btn btn-primary", text: t("ui.data.pick.open", { name: project.name }), onclick: () => setCurrentProject(project) }),
    ),
  );
  root.querySelector("#data-picker-link").textContent = projects.length ? t("ui.soon.go_projects") : t("ui.projects.new");
}

/**
 * Show the Data page.
 * @param {HTMLElement} root - the element that holds the cloned `view-data` template.
 * @param {Function} restart - draws the page again (used when another project becomes the current one).
 * @returns {Function} stops everything the page started (polling, drag and drop, observers); call it when the
 *   person leaves the page.
 */
export function showData(root, restart) {
  const controller = new AbortController();
  const { signal } = controller;
  const shown = currentProject();

  document.addEventListener(
    "cl:project",
    () => {
      if ((currentProject()?.id ?? null) !== (shown?.id ?? null)) {
        restart();
      }
    },
    { signal },
  );

  if (shown === null) {
    showPicker(root);
    document.addEventListener("cl:language", () => showPicker(root), { signal });
  } else {
    api(`/api/projects/${shown.id}`, { quiet: true }).then(
      (project) => (signal.aborted ? undefined : mountLibrary(root, project, signal)),
      (error) => {
        if (signal.aborted) {
          return;
        }
        if (error.status === 404) {
          setCurrentProject(null);  // the project is gone (deleted elsewhere): the page restarts with the picker
          return;
        }
        root.querySelector("#data-loading").hidden = true;
        root.querySelector("#data-error-text").textContent = errorText(error);
        root.querySelector("#data-error").hidden = false;
      },
    );
  }
  return () => controller.abort();
}
