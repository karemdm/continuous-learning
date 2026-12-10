/**
 * The Label page (`#/p/<id>/label[/<task>/<job>]`): labelling the images of the project one by one. The router makes
 * the project of the address the current one before it draws the page; the real work is in
 * `components/label/label-screen.js` (classes of the whole image) and `components/boxes/box-screen.js` (boxes, polygons and masks).
 * @module pages/label
 */

import { mountBoxes } from "../components/boxes/box-screen.js";
import { mountLabel } from "../components/label/label-screen.js";
import { mountSplitter } from "../components/label-splitter.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { startLoading } from "../shell/loading.js";
import { BOX_TYPES, SHAPE_TYPES, withTypes } from "../shell/types.js";
import { showShortcuts } from "../shell/shortcuts-dialog.js";

/**
 * Show the Label page.
 * @param {HTMLElement} root - the element that holds the cloned `view-label` template.
 * @param {Function} restart - draws the page again (used when another project becomes the current one).
 * @param {{task: number, job: number|null}|null} [scope] - label only a task or a job (`#/label/<task>/<job>`).
 * @returns {Function} stops everything the page started (shortcuts, observers, listeners); call it when the
 *   person leaves the page.
 */
export function showLabel(root, restart, scope = null) {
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
  const splitter = mountSplitter({ handle: root.querySelector("#label-splitter"), layout: root.querySelector("#label-layout"), signal });
  document.addEventListener("cl:language", splitter.refresh, { signal });

  const stopLoading = startLoading(root.querySelector("#label-loading"), "stage", restart, 0);
  api(`/api/projects/${shown.id}`, { quiet: true }).then(withTypes).then(
    (project) => {
      if (signal.aborted) {
        return undefined;
      }
      // boxes, and the polygons and masks of segmentation (issue #225), share the workspace of shapes
      const drawn = BOX_TYPES.has(project.type) || SHAPE_TYPES.has(project.type);
      return drawn ? mountBoxes(root, project, signal, scope, restart) : mountLabel(root, project, signal, scope);
    },
    (error) => {
      if (signal.aborted) {
        return;
      }
      if (error.status === 404) {
        setCurrentProject(null);  // the project is gone (deleted elsewhere): the page restarts and says so
        return;
      }
      root.querySelector("#label-loading").hidden = true;
      root.querySelector("#label-error-text").textContent = errorText(error);
      root.querySelector("#label-error").hidden = false;
    },
  );
  return () => {
    stopLoading();
    controller.abort();
  };
}
