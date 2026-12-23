/**
 * The addresses of the interface and how to read them.
 *
 * Application pages: `#/projects` (the list, the home), `#/activity` (the jobs and versions of every project), `#/settings` and `#/settings/trash` (the deleted projects). Everything about one project lives under
 * `#/p/<id>/<section>`: `overview`, `data`, `label[/<task>[/<job>]]`, `models[/<tab>]` (`train`, `runs` or
 * `versions`), `evaluate` and `settings`.
 * The first addresses of the application (`#/data`, `#/label/<task>/<job>`, `#/projects/<id>`, ...) are still
 * understood: `legacyRedirect` gives the new address, using the project the person opened last. These functions
 * are pure (no page, no storage), so they are tested alone.
 * @module shell/routes
 */

/** The sections of a project, in the order of the navigation. */
const SECTIONS = ["overview", "data", "label", "models", "evaluate", "settings"];
/** The pages under `#/settings/`, given as the `tab` of the settings route. */
export const SETTINGS_PAGES = ["trash"];
/** The tabs of the application settings, in order: `#/settings/<tab>` opens one of them (General is `#/settings`). */
export const SETTINGS_TABS = ["general", "shortcuts", "templates", "components", "storage"];
/** The tabs of Models, in order: the address `#/p/<id>/models/<tab>` opens one of them. */
export const MODELS_TABS = ["train", "runs", "versions"];

const PROJECT_ID = /^p\d+$/;
const NUMBER = /^\d+$/;

/**
 * Build the address of a section of a project.
 * @param {string} projectId - the project id.
 * @param {string} [section] - one of SECTIONS (default "overview").
 * @param {number|null} [task] - for Label: limit it to this task.
 * @param {number|null} [job] - for Label: limit it to this job (needs a task).
 * @param {Object<string, string>} [query] - the query of the address (for example `{ class: "c001,c004" }`).
 * @returns {string} for example "#/p/p0001/label/2/3" or "#/p/p0001/data?class=c001,c004".
 */
export function projectHref(projectId, section = "overview", task = null, job = null, query = {}) {
  const base = `#/p/${projectId}/${section}`;
  const path = section !== "label" || task === null ? base : job === null ? `${base}/${task}` : `${base}/${task}/${job}`;
  return path + queryString(query);
}

/** The last address of Label of each project (the image, the segment and the walk on screen), by project id. */
const labelAddresses = new Map();

/**
 * Remember the address of Label of a project, so the Label link of the sidebar opens the same place again.
 * @param {string} projectId - the project id.
 * @param {string} hash - the address (`#/p/p0001/label/1?segment=labeled&image=...`).
 */
export function rememberLabelAddress(projectId, hash) {
  labelAddresses.set(projectId, hash);
}

/**
 * Give the address of Label of a project: the one remembered last, else the start of Label.
 * @param {string} projectId - the project id.
 * @returns {string} the address.
 */
export function labelAddress(projectId) {
  return labelAddresses.get(projectId) ?? projectHref(projectId, "label");
}

/**
 * Build the address of Models, with its tab.
 * @param {string} projectId - the project id.
 * @param {string|null} [tab] - one of MODELS_TABS; null (or any other word) leaves the tab to the page, which opens the
 *   one the person used last.
 * @param {Object<string, string>} [query] - the query of the address.
 * @returns {string} for example "#/p/p0001/models/versions".
 */
export function modelsHref(projectId, tab = null, query = {}) {
  return `#/p/${projectId}/models${MODELS_TABS.includes(tab) ? `/${tab}` : ""}${queryString(query)}`;
}

/**
 * Write the query of an address: `?key=value&...`, the commas of a list kept as they are so it reads well.
 * @param {Object<string, string>} query - the pairs; an empty value leaves the key out.
 * @returns {string} "" when there is nothing to write, else the text with its "?".
 */
function queryString(query) {
  const pairs = Object.entries(query).filter(([, value]) => value !== "");
  const text = pairs.map(([key, value]) => `${encodeURIComponent(key)}=${encodeURIComponent(value).replace(/%2C/g, ",")}`).join("&");
  return text === "" ? "" : `?${text}`;
}

/**
 * Read the query of an address.
 * @param {string} hash - `window.location.hash`, with or without a query.
 * @returns {Object<string, string>} the pairs (the last of a repeated key wins); empty when there is no query.
 */
export function readQuery(hash) {
  const at = hash.indexOf("?");
  const found = {};
  if (at === -1) {
    return found;
  }
  for (const part of hash.slice(at + 1).split("&")) {
    const [key, ...rest] = part.split("=");
    if (key !== "") {
      try {
        found[decodeURIComponent(key)] = decodeURIComponent(rest.join("="));
      } catch (error) {
        // a broken escape is ignored: the address still opens
      }
    }
  }
  return found;
}

/**
 * Give an address the same path with one query key set (or removed).
 * @param {string} hash - `window.location.hash`.
 * @param {string} key - the query key.
 * @param {string} value - its value; an empty one removes the key.
 * @returns {string} the new address.
 */
export function withQueryKey(hash, key, value) {
  const at = hash.indexOf("?");
  const path = at === -1 ? hash : hash.slice(0, at);
  return path + queryString({ ...readQuery(hash), [key]: value });
}

/**
 * Read an address.
 * @param {string} hash - `window.location.hash`.
 * @returns {{kind: string, projectId: string|null, section: string|null, scope: {task: number, job: number|null}|null, tab: string|null, query: Object<string, string>}}
 *   `kind` is "projects", "activity", "settings" (the settings of the application), "project" (a section of a project) or
 *   "not-found" (an address under `#/p/` that names no valid project); `scope` is the task and job of a Label
 *   address, or null; `tab` is the tab of a Models address (its old `?tab=` counts too) or the page under
 *   `#/settings/` (`trash`, or one of the settings tabs), else null; `query` is what
 *   follows the "?" of the address.
 */
export function parseHash(hash) {
  const query = readQuery(hash);
  const parts = hash.split("?")[0].replace(/^#\/?/, "").split("/");
  const none = { projectId: null, section: null, scope: null, tab: null, query };
  if (parts[0] === "activity") {
    return { kind: "activity", ...none };
  }
  if (parts[0] === "settings") {
    return { kind: "settings", ...none, tab: [...SETTINGS_PAGES, ...SETTINGS_TABS].includes(parts[1]) && parts.length === 2 ? parts[1] : null };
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
  const tab = section === "models" ? [task, query.tab].find((word) => MODELS_TABS.includes(word)) ?? null : null;
  return { kind: "project", projectId: id, section, scope, tab, query };
}

/**
 * Give the address an old or incomplete one stands for.
 * @param {string} hash - `window.location.hash`.
 * @param {string|null} currentId - the project the person opened last (null when there is none).
 * @returns {string|null} the address to go to (an unknown one becomes `#/projects`), or null when this one is already right.
 */
export function legacyRedirect(hash, currentId) {
  const parts = hash.split("?")[0].replace(/^#\/?/, "").split("/");
  const [first, second, third] = parts;
  if (first === "p") {
    const parsed = parseHash(hash);
    if (parsed.kind !== "project") {
      return null;
    }
    if (parsed.section === "models") {
      const query = { ...parsed.query };
      delete query.tab;  // the tab is part of the path now
      const asked = modelsHref(parsed.projectId, parsed.tab, query);
      return asked === hash ? null : asked;
    }
    const wanted = projectHref(parsed.projectId, parsed.section, parsed.scope?.task ?? null, parsed.scope?.job ?? null, parsed.query);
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
  if (first === "") {
    return null;  // no address yet: the list opens as it is
  }
  if (first === "settings" && parts.length === 2 && [...SETTINGS_PAGES, ...SETTINGS_TABS].includes(second)) {
    return null;
  }
  const askedTab = readQuery(hash).tab;
  if (first === "settings" && parts.length === 1 && SETTINGS_TABS.includes(askedTab)) {
    return askedTab === "general" ? "#/settings" : `#/settings/${askedTab}`;  // `?tab=` as on the pages of a project
  }
  if (first === "settings" || first === "projects" || first === "activity") {
    return parts.length === 1 ? null : `#/${first}`;  // a tail the page does not know is dropped
  }
  return "#/projects";  // an unknown address is the list
}
