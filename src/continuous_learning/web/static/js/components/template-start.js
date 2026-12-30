/**
 * "Start from" of the New project dialog: an empty project (the default), a saved template or the classes of
 * another project. Choosing one shows what it holds before the project is created; the annotation types then come
 * from it, so the cards of the types are put away. Nothing is shown when there is nothing to start from.
 * @module components/template-start
 */

import { api, quietly } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { templatePreview } from "./template-preview.js";

/**
 * Read what a project can start from.
 * @returns {Promise<{templates: Array<Object>, projects: Array<{id: string, name: string}>}>} the saved templates and the
 *   projects (empty lists when the server cannot be asked).
 */
async function readSources() {
  const [templates, projects] = await Promise.all([
    quietly(api("/api/templates", { quiet: true })),
    quietly(api("/api/projects", { quiet: true })),
  ]);
  return { templates: templates?.templates ?? [], projects: newestFirst(projects?.projects ?? []) };
}

/**
 * Put the projects in the order of the Projects list: the most recently changed first.
 * @param {Array<{id: string, updated: string}>} projects - the projects.
 * @returns {Array<{id: string, updated: string}>} a new array, newest first (the id breaks a tie).
 */
function newestFirst(projects) {
  return [...projects].sort((a, b) => b.updated.localeCompare(a.updated) || b.id.localeCompare(a.id));
}

/**
 * Build one group of choices of the list.
 * @param {string} label - the title of the group.
 * @param {string} kind - `template` or `project`, the start of each value.
 * @param {Array<{id: string, name: string}>} items - the choices.
 * @returns {HTMLElement[]} the group, or nothing when there is no choice.
 */
function sourceGroup(label, kind, items) {
  if (items.length === 0) {
    return [];
  }
  return [el("optgroup", { label }, ...items.map((item) => el("option", { value: `${kind}:${item.id}`, text: item.name })))];
}

/**
 * Build the list of choices.
 * @param {{templates: Array<Object>, projects: Array<Object>}} sources - what there is.
 * @returns {HTMLSelectElement} the `<select>`.
 */
function sourceSelect({ templates, projects }) {
  return el(
    "select",
    { id: "np-source", class: "input", "aria-labelledby": "np-source-label" },
    el("option", { value: "", text: t("ui.template.start.empty") }),
    ...sourceGroup(t("ui.template.start.templates"), "template", templates),
    ...sourceGroup(t("ui.template.start.projects"), "project", projects),
  );
}

/**
 * Show what the chosen source holds.
 * @param {HTMLSelectElement} select - the list of choices.
 * @param {HTMLElement} preview - where the preview goes.
 * @param {Array<Object>} templates - the saved templates.
 * @returns {Promise<void>} resolves when the preview is drawn.
 */
async function showPreview(select, preview, templates) {
  const value = select.value;
  const [kind, id] = value.split(":");
  preview.replaceChildren();
  if (kind === "template") {
    preview.append(templatePreview(templates.find((item) => item.id === id)));
  } else if (kind === "project") {
    const draft = await quietly(api(`/api/projects/${id}/template-draft`, { quiet: true }));
    if (draft && select.value === value) {
      preview.append(templatePreview({ ...draft, description: "" }));
    }
  }
}

/**
 * Give what the body of `POST /api/projects` needs to start from the chosen source.
 * @param {HTMLSelectElement} select - the list of choices.
 * @returns {Object} `{template}`, `{classes_from}` or nothing (an empty project).
 */
function sourceBody(select) {
  const [kind, id] = select.value.split(":");
  if (kind === "template") {
    return { template: id };
  }
  return kind === "project" ? { classes_from: id } : {};
}

/**
 * Build the "Start from" field.
 * @param {Function} onChange - called with true when a template or a project is chosen, false for an empty project.
 * @returns {Promise<{row: HTMLElement, source: Function, names: string[]}|null>} the field, a function that gives what
 *   to send in the body of `POST /api/projects`, and the names the projects have now; null when there is nothing to
 *   start from.
 */
export async function startFromField(onChange) {
  const sources = await readSources();
  if (sources.templates.length === 0 && sources.projects.length === 0) {
    return null;
  }
  const select = sourceSelect(sources);
  const preview = el("div", { id: "np-source-preview", "aria-live": "polite" });
  const row = el(
    "div",
    { class: "field template-start" },
    el("label", { class: "field-label", id: "np-source-label", for: "np-source", text: t("ui.template.start.label") }),
    select,
    el("p", { class: "muted field-hint", text: t("ui.template.start.hint") }),  // what a template or a project brings
    preview,
  );
  select.addEventListener("change", () => {
    onChange(select.value !== "");
    showPreview(select, preview, sources.templates);
  });
  return { row, source: () => sourceBody(select), names: sources.projects.map((item) => item.name) };
}
