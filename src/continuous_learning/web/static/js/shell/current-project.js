/**
 * The current project: the one the address names (`#/p/<id>/...`) and, after that, the one the person opened
 * last. The sidebar and the top bar show it, and the old addresses (`#/data`, `#/label`) lead to it. Only the id is
 * remembered in the browser; the name is read again from the API, so a rename is never stale.
 * @module shell/current-project
 */

import { api } from "./api.js";
import { projectHref } from "./routes.js";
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
 * Give the id of the project the person opened last, even before it is read again from the API.
 * @returns {string|null} the id, or null when none is remembered.
 */
export function lastProjectId() {
  const id = current?.id ?? readSetting(STORAGE_KEY, "");
  return ID_PATTERN.test(id ?? "") ? id : null;
}

/**
 * Give the address of a section of the current project (Projects when there is none).
 * @param {string} section - one of the sections, for example "data".
 * @param {number|null} [task] - for Label: limit it to this task.
 * @param {number|null} [job] - for Label: limit it to this job.
 * @param {Object<string, string>} [query] - the query of the address (for example `{ reserve: "1" }`).
 * @returns {string} for example "#/p/p0001/data".
 */
export function sectionHref(section, task = null, job = null, query = {}) {
  const id = lastProjectId();
  return id === null ? "#/projects" : projectHref(id, section, task, job, query);
}

/**
 * Choose the current project (or none) and remember it. Sends `cl:project` on `document`.
 * @param {{id: string, name: string}|null} project - the project, or null to clear.
 */
export function setCurrentProject(project) {
  current = project === null ? null : { id: project.id, name: project.name };
  writeSetting(STORAGE_KEY, current === null ? "" : current.id);
  document.dispatchEvent(new CustomEvent("cl:project"));
}

/**
 * Make the project of the address the current one, reading it from the API when it is not yet.
 * @param {string} id - the project id of the address.
 * @returns {Promise<{found: boolean, error: Error|null, project: Object|null}>} `found` is false when the project does
 *   not exist (and the remembered one is forgotten if it was this id); `error` is set when the project could not be
 *   read for another reason (the server is busy, the network blinked); `project` is what the API gave, so the page
 *   need not read it again (null when it was already the current one).
 */
export async function openProject(id) {
  if (current?.id === id) {
    return { found: true, error: null, project: null };
  }
  try {
    const project = await api(`/api/projects/${id}`, { quiet: true });
    setCurrentProject(project);
    return { found: true, error: null, project };
  } catch (error) {
    if (error.status === 404) {
      if (lastProjectId() === id) {
        setCurrentProject(null);
      }
      return { found: false, error: null, project: null };
    }
    return { found: false, error, project: null };
  }
}
