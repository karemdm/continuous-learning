/**
 * The Label page (`#/label`): labelling the images of the current project one by one.
 *
 * With no current project it says so and lists the projects to pick (one click each), or links to Projects to
 * create the first one. The real work is in `components/label-screen.js`.
 * @module pages/label
 */

import { mountLabel } from "../components/label-screen.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showShortcuts } from "../shell/shortcuts-dialog.js";

const MAX_PICKS = 12;

/**
 * Show the prompt to pick a project.
 * @param {HTMLElement} root - the page.
 * @returns {Promise<void>} resolves when the prompt shows the projects (or that there are none).
 */
async function showPicker(root) {
  root.querySelector("#label-loading").hidden = true;
  root.querySelector("#label-picker").hidden = false;
  let projects = [];
  try {
    ({ projects } = await api("/api/projects", { quiet: true }));
  } catch (error) {
    root.querySelector("#label-error-text").textContent = errorText(error);
    root.querySelector("#label-error").hidden = false;
  }
  if (!root.isConnected) {
    return;
  }
  root.querySelector("#label-picker-text").textContent = projects.length ? t("ui.label.pick.some") : t("ui.label.pick.none");
  root.querySelector("#label-picker-list").replaceChildren(
    ...[...projects].reverse().slice(0, MAX_PICKS).map((project) =>
      el("button", { type: "button", class: "btn btn-primary", text: t("ui.data.pick.open", { name: project.name }), onclick: () => setCurrentProject(project) }),
    ),
  );
  root.querySelector("#label-picker-link").textContent = projects.length ? t("ui.soon.go_projects") : t("ui.projects.new");
}

/**
 * Show the Label page.
 * @param {HTMLElement} root - the element that holds the cloned `view-label` template.
 * @param {Function} restart - draws the page again (used when another project becomes the current one).
 * @returns {Function} stops everything the page started (shortcuts, observers, listeners); call it when the
 *   person leaves the page.
 */
export function showLabel(root, restart) {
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
  root.querySelector("#label-keys").addEventListener("click", showShortcuts);

  if (shown === null) {
    showPicker(root);
    document.addEventListener("cl:language", () => showPicker(root), { signal });
  } else {
    api(`/api/projects/${shown.id}`, { quiet: true }).then(
      (project) => (signal.aborted ? undefined : mountLabel(root, project, signal)),
      (error) => {
        if (signal.aborted) {
          return;
        }
        if (error.status === 404) {
          setCurrentProject(null);  // the project is gone (deleted elsewhere): the page restarts with the picker
          return;
        }
        root.querySelector("#label-loading").hidden = true;
        root.querySelector("#label-error-text").textContent = errorText(error);
        root.querySelector("#label-error").hidden = false;
      },
    );
  }
  return () => controller.abort();
}
