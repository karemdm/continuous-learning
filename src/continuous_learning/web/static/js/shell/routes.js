/**
 * The addresses of the interface and how to read them.
 *
 * Application pages: `#/projects` (the list, the home) and `#/settings`. Everything about one project lives under
 * `#/p/<id>/<section>`: `overview`, `data`, `label[/<task>[/<job>]]`, `models`, `evaluate` and `settings`.
 * The first addresses of the application (`#/data`, `#/label/<task>/<job>`, `#/projects/<id>`, ...) are still
 * understood: `legacyRedirect` gives the new address, using the project the person opened last. These functions
 * are pure (no page, no storage), so they are tested alone.
 * @module shell/routes
 */

/** The sections of a project, in the order of the navigation. */
export const SECTIONS = ["overview", "data", "label", "models", "evaluate", "settings"];

const PROJECT_ID = /^p\d+$/;
const NUMBER = /^\d+$/;

/**
 * Build the address of a section of a project.
 * @param {string} projectId - the project id.
 * @param {string} [section] - one of SECTIONS (default "overview").
 * @param {number|null} [task] - for Label: limit it to this task.
 * @param {number|null} [job] - for Label: limit it to this job (needs a task).
 * @returns {string} for example "#/p/p0001/label/2/3".
 */
export function projectHref(projectId, section = "overview", task = null, job = null) {
  const base = `#/p/${projectId}/${section}`;
  if (section !== "label" || task === null) {
    return base;
  }
  return job === null ? `${base}/${task}` : `${base}/${task}/${job}`;
}

/**
 * Read an address.
 * @param {string} hash - `window.location.hash`.
 * @returns {{kind: string, projectId: string|null, section: string|null, scope: {task: number, job: number|null}|null}}
 *   `kind` is "projects", "settings" (the settings of the application), "project" (a section of a project) or
 *   "not-found" (an address under `#/p/` that names no valid project); `scope` is the task and job of a Label
 *   address, or null.
 */
export function parseHash(hash) {
  const parts = hash.replace(/^#\/?/, "").split("/");
  const none = { projectId: null, section: null, scope: null };
  if (parts[0] === "settings") {
    return { kind: "settings", ...none };
  }
  if (parts[0] !== "p") {
    return { kind: "projects", ...none };
  }
  const [, id, name, task, job] = parts;
  if (!PROJECT_ID.test(id ?? "")) {
    return { kind: "not-found", ...none };
  }
  const section = SECTIONS.includes(name) ? name : "overview";
  const scope = section === "label" && NUMBER.test(task ?? "") ? { task: Number(task), job: NUMBER.test(job ?? "") ? Number(job) : null } : null;
  return { kind: "project", projectId: id, section, scope };
}

/**
 * Give the address an old or incomplete one stands for.
 * @param {string} hash - `window.location.hash`.
 * @param {string|null} currentId - the project the person opened last (null when there is none).
 * @returns {string|null} the address to go to, or null when this one is already right.
 */
export function legacyRedirect(hash, currentId) {
  const parts = hash.replace(/^#\/?/, "").split("/");
  const [first, second, third] = parts;
  if (first === "p") {
    const parsed = parseHash(hash);
    if (parsed.kind !== "project") {
      return null;
    }
    const wanted = projectHref(parsed.projectId, parsed.section, parsed.scope?.task ?? null, parsed.scope?.job ?? null);
    return wanted === hash ? null : wanted;
  }
  if (first === "projects" && PROJECT_ID.test(second ?? "")) {
    return projectHref(second);
  }
  if (SECTIONS.includes(first) && first !== "settings") {
    if (currentId === null) {
      return "#/projects";
    }
    const task = first === "label" && NUMBER.test(second ?? "") ? Number(second) : null;
    const job = task !== null && NUMBER.test(third ?? "") ? Number(third) : null;
    return projectHref(currentId, first, task, job);
  }
  return null;
}
