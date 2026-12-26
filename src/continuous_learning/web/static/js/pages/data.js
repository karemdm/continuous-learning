/**
 * The Data page (`#/p/<id>/data`): the images of the project, with the import and the grid. The router makes the
 * project of the address the current one before it draws the page; the real work is in `components/data-library.js`.
 * @module pages/data
 */

import { mountLibrary } from "../components/data-library.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { startLoading } from "../shell/loading.js";
import { withTypes } from "../shell/types.js";

/**
 * Show the Data page.
 * @param {HTMLElement} root - the element that holds the cloned `view-data` template.
 * @param {Function} restart - draws the page again (used when another project becomes the current one).
 * @param {Object|null} [opened] - the project as the API gave it just now (null: it is read here).
 * @returns {Function} stops everything the page started (polling, drag and drop, observers); call it when the
 *   person leaves the page.
 */
export function showData(root, restart, opened = null) {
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

  const stopLoading = startLoading(root.querySelector("#data-loading"), "tiles", restart, 0);
  const read = opened === null ? api(`/api/projects/${shown.id}`, { quiet: true }) : Promise.resolve(opened);
  read.then(withTypes).then(
    (project) => (signal.aborted ? undefined : mountLibrary(root, project, signal)),
    (error) => {
      if (signal.aborted) {
        return;
      }
      if (error.status === 404) {
        setCurrentProject(null);  // the project is gone (deleted elsewhere): the page restarts and says so
        return;
      }
      root.querySelector("#data-loading").hidden = true;
      root.querySelector("#data-error-text").textContent = errorText(error);
      root.querySelector("#data-error").hidden = false;
    },
  );
  return () => {
    stopLoading();
    controller.abort();
  };
}
