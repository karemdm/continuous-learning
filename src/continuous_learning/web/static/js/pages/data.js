/**
 * The Data page (`#/p/<id>/data`): the images of the project, with the import and the grid. The router makes the
 * project of the address the current one before it draws the page; the real work is in `components/data-library.js`.
 * @module pages/data
 */

import { drawDamagedProject, readTasksOrDamage } from "../components/damaged-project.js";
import { mountLibrary } from "../components/data-library.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { dataShape, startLoading } from "../shell/loading.js";
import { parseHash } from "../shell/routes.js";
import { withTypes } from "../shell/types.js";

/** Leave a project that went to the trash: forget it and open the Projects list. */
function leaveProject() {
  setCurrentProject(null);
  window.location.hash = "#/projects";
}

/**
 * Mount the library, or, when a data file of the project cannot be read, say which one and what to do.
 * @param {HTMLElement} root - the page.
 * @param {Object} project - the project with its types (see `withTypes`).
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @returns {Promise<void>} resolves when the page is shown.
 */
async function mountOrExplain(root, project, signal) {
  const { tasks, file } = await readTasksOrDamage(project);
  if (signal.aborted) {
    return;
  }
  if (file === null) {
    await mountLibrary(root, project, signal, tasks);
    return;
  }
  root.querySelector("#data-loading").hidden = true;
  drawDamagedProject(root.querySelector("#data-damaged"), { project, file, onTrashed: leaveProject });
}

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

  const stopLoading = startLoading(root.querySelector("#data-loading"), dataShape(parseHash(window.location.hash).query.tab), restart, 0);
  const read = opened === null ? api(`/api/projects/${shown.id}`, { quiet: true }) : Promise.resolve(opened);
  read.then(withTypes).then(
    (project) => (signal.aborted ? undefined : mountOrExplain(root, project, signal)),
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
