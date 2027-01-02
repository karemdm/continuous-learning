/**
 * The views of the Data page: a **Views** chip next to the tag filter opens a panel with the filters saved with a
 * name (`/api/projects/{id}/views`). A view keeps the state or review segment, the level, the classes, the tags, the
 * file name search and the marks (flagged, checked, geometry issues, open notes); choosing one applies it, and each row can be renamed or deleted (with an Undo). The view
 * applied stays in the address (`?view=v001`) while the page shows its filters, so a reload or a link opens it again.
 * A view only helps to find images: it never changes what a model learns or measures.
 * @module components/data/data-views
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { confirmOnEnter, openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { ALL, withClassIds, statusSegment } from "../../shell/image-filter.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { readQuery, withQueryKey } from "../../shell/routes.js";
import { showToast } from "../../shell/toast.js";
import { NO_MARKS, marksChosen } from "../image-flags.js";
import { createPopover } from "../popover.js";
import { putMarks } from "./data-flags.js";
import { paint } from "./data-paint.js";
import { showFilter } from "./data-review.js";
import { FILTER_SEGMENTS, gridScope, routeWithSearch } from "./data-state.js";

/** The query key of the view applied. */
const VIEW_KEY = "view";
/** The longest view name (the server says the same). */
const VIEW_NAME_MAX = 60;
const UNDO_MS = 8000;
const PANEL_ID = "data-views-panel";

/**
 * Give the path of the views of a project.
 * @param {string} projectId - the project id.
 * @returns {string} the path.
 */
function viewsPath(projectId) {
  return `/api/projects/${projectId}/views`;
}

/**
 * Give what the page is filtered by now, in the shape a view keeps.
 * @param {Object} s - the state of the page.
 * @returns {{kind: string, class_ids: string[], level: string|null, include_reference: boolean, tags: string[], tag_mode: string, search: string, marks: Object}}
 *   the filter; a filter by states (`status`) is kept as its segment (In progress as To label).
 */
export function filterOfPage(s) {
  const { filter } = s;
  return {
    kind: filter.kind === "status" ? statusSegment(filter) : filter.kind,
    class_ids: [...(filter.classIds ?? [])],
    level: filter.level ?? null,
    include_reference: Boolean(filter.includeReference),
    tags: [...s.tags.names],
    tag_mode: s.tags.mode,
    search: s.nameText,
    marks: { ...s.marks },
  };
}

/**
 * Tell whether two view filters show the same images (the order of the classes and the case of the tags aside).
 * @param {Object} first - a view filter.
 * @param {Object} second - another one.
 * @returns {boolean} true when they agree.
 */
export function sameViewFilter(first, second) {
  const key = (filter) => JSON.stringify([
    filter.kind,
    [...filter.class_ids].sort(),
    filter.level ?? null,
    Boolean(filter.include_reference),
    filter.tags.map((name) => name.toLowerCase()).sort(),
    filter.tags.length > 1 ? filter.tag_mode : "any",
    filter.search.trim(),
    markKey(filter.marks ?? NO_MARKS),
  ]);
  return key(first) === key(second);
}

/**
 * Give the marks of a view filter in one fixed shape, so a view saved before the marks matches a page without any.
 * @param {{flagged?: boolean, checked?: boolean|null, issues?: boolean, notes?: boolean}} marks - the marks.
 * @returns {Array<boolean|null>} flagged, checked, issues and notes.
 */
function markKey(marks) {
  return [Boolean(marks.flagged), marks.checked ?? null, Boolean(marks.issues), Boolean(marks.notes)];
}

/**
 * Give the filter of the grid a view asks for; classes that no longer exist are left out.
 * @param {Object} s - the state of the page.
 * @param {Object} filter - the view filter.
 * @returns {Object} the `ImageFilter` of the page.
 */
function pageFilter(s, filter) {
  const classIds = filter.class_ids.filter((id) => s.classes.some((item) => item.id === id));
  if (FILTER_SEGMENTS.has(filter.kind) || filter.kind === "level") {
    return { kind: filter.kind === "status" ? statusSegment(filter) : filter.kind, classIds, level: filter.level ?? null, includeReference: filter.include_reference };
  }
  if (filter.kind === "all" || filter.kind === "class") {
    return withClassIds(ALL, classIds);
  }
  return { kind: filter.kind, classIds: filter.kind === "reference" ? [] : classIds };
}

/**
 * Build the Saved filters chip and its panel (its help in the tooltip and on top of the panel), after the tag filter, and read the views of the project.
 * @param {Object} s - the state of the page.
 */
export function buildViews(s) {
  s.viewWanted = readQuery(window.location.hash)[VIEW_KEY] ?? null;  // kept until the views are read
  s.viewsLabel = el("span", { class: "data-views-label" });
  s.viewsButton = el("button", { type: "button", class: "chip data-views-button", "aria-haspopup": "dialog", "aria-controls": PANEL_ID }, icon("bookmark"), s.viewsLabel);
  s.viewsPanel = el("div", { class: "popover-panel data-views-panel", id: PANEL_ID, role: "dialog", hidden: true });
  const element = el("div", { class: "popover data-views" }, s.viewsButton, s.viewsPanel);
  s.viewsPopover = createPopover({ wrapper: element, button: s.viewsButton, panel: s.viewsPanel, onOpen: () => paintPanel(s) });
  s.tagFilter.element.after(element);
  s.followTagRename = () => followTagRename(s);
  paintViews(s);
}

/**
 * Read the views again after a tag was renamed (the server renamed it in the views too), so the view applied stays.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the views are read and the chip is drawn.
 */
async function followTagRename(s) {
  await readViews(s);
  paintViews(s);
}

/**
 * Leave the classes that no longer exist out of a view for good: it keeps the rest, stays the view applied and says
 * once what left (it does not come back at the next use).
 * @param {Object} s - the state of the page.
 * @param {Object} view - the view, changed in place.
 * @returns {Promise<void>} resolves when the view is saved again.
 */
async function dropGoneClasses(s, view) {
  const gone = view.filter.class_ids.filter((id) => !s.classes.some((item) => item.id === id));
  if (gone.length === 0) {
    return;
  }
  view.filter = { ...view.filter, class_ids: view.filter.class_ids.filter((id) => !gone.includes(id)) };
  showToast(t("ui.views.gone", { names: gone.join(", ") }), { kind: "info" });
  try {
    await api(`${viewsPath(s.project.id)}/${view.id}`, { method: "PATCH", body: { filter: view.filter }, quiet: true });
  } catch {
    return;  // the view keeps them on the server; the next use says it again
  }
  await readViews(s);
  paintViews(s);
}

/**
 * Read the views of the project.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when they are read (none when they cannot be).
 */
async function readViews(s) {
  try {
    s.views = (await api(viewsPath(s.project.id), { quiet: true })).views;
  } catch {
    s.views = [];
  }
}

/**
 * Open the view the address names (`?view=v001`): its filters are put on the page before the first list is read.
 * A view that no longer exists leaves the address and says so.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the views are read and the one asked for is applied.
 */
export async function restoreView(s) {
  await readViews(s);
  const wanted = s.viewWanted;
  s.viewWanted = null;
  if (!wanted || s.signal.aborted) {
    paintViews(s);
    return;
  }
  const view = s.views.find((item) => item.id === wanted);
  if (view) {
    putView(s, view);
    await dropGoneClasses(s, view);
  } else {
    showToast(t("error.view_not_found"), { kind: "error" });
  }
  paintViews(s);
}

/**
 * Put the filters of a view on the page state and its widgets, without reading the list.
 * @param {Object} s - the state of the page.
 * @param {Object} view - the view.
 */
export function putView(s, view) {
  const { filter } = view;
  s.filter = pageFilter(s, filter);
  s.filters.set(s.filter);
  const segment = FILTER_SEGMENTS.has(s.filter.kind) ? s.filter.kind : null;
  s.reviewFilter.set({ segment, level: segment ? s.filter.level : null, includeReference: Boolean(s.filter.includeReference) });
  s.tags = { names: [...filter.tags], mode: filter.tag_mode };
  s.tagFilter.set(s.tags);
  putMarks(s, filter.marks ?? NO_MARKS);
  s.nameText = filter.search.trim();
  s.imageSearch.set(s.nameText);
  window.history.replaceState(null, "", routeWithSearch(window.location.hash, s.nameText));
  if (s.nameText !== "") {
    s.search.showName();  // the name of the view is in the file name box: the field shows that box
  }
  s.viewId = view.id;
  s.grid.setScope(gridScope(s, s.scope));
}

/**
 * Apply a view chosen in the panel: its filters are put on the page and the list is read again.
 * @param {Object} s - the state of the page.
 * @param {Object} view - the view.
 */
function applyView(s, view) {
  s.viewsPopover.close(true);
  putView(s, view);
  showFilter(s);
  dropGoneClasses(s, view);
}

/**
 * Write the chip ("Views", or the name of the view applied) and keep the view in the address while the page still
 * shows its filters; a change of filter leaves the view.
 * @param {Object} s - the state of the page.
 */
export function paintViews(s) {
  if (!s.viewsButton || s.viewWanted) {
    return;  // the views are not read yet: the view of the address stays
  }
  const view = s.views.find((item) => item.id === s.viewId);
  if (!view || !sameViewFilter(view.filter, filterOfPage(s))) {
    s.viewId = null;
  }
  const shown = s.viewId === null ? null : view;
  s.viewsLabel.textContent = shown ? t("ui.views.applied", { name: shown.name }) : t("ui.views.button");
  s.viewsButton.setAttribute("aria-pressed", String(shown !== null));
  s.viewsButton.title = t("ui.views.tooltip");
  s.viewsPanel.setAttribute("aria-label", t("ui.views.title"));
  const next = withQueryKey(window.location.hash, VIEW_KEY, s.viewId ?? "");
  if (next !== window.location.hash) {
    window.history.replaceState(null, "", next);
  }
}

/**
 * Tell whether the page shows every image (nothing to save as a view).
 * @param {Object} s - the state of the page.
 * @returns {boolean} true when no filter of a view narrows the list.
 */
function showsEverything(s) {
  const filter = filterOfPage(s);
  return filter.kind === "all" && filter.class_ids.length === 0 && filter.tags.length === 0 && filter.search === "" && !marksChosen(filter.marks);
}

/**
 * Draw the panel: what a saved filter is, a row per saved filter (apply, rename, delete) or the empty state, then
 * Save these filters.
 * @param {Object} s - the state of the page.
 */
function paintPanel(s) {
  const rows = s.views.map((view) => viewRow(s, view));
  const list = rows.length > 0 ? el("ul", { class: "data-views-list" }, ...rows) : el("p", { class: "muted data-views-empty", text: t("ui.views.empty") });
  const everything = showsEverything(s);
  const applied = s.views.find((view) => view.id === s.viewId) ?? null;  // the filters are its own: nothing new to save
  const save = el("button", { type: "button", class: "btn btn-secondary btn-sm popover-item data-views-save", disabled: everything || applied !== null }, icon("plus"), el("span", { text: t("ui.views.save") }));
  save.addEventListener("click", () => askName(s, null));
  const note = everything ? t("ui.views.save_hint") : applied && t("ui.views.save_same", { name: applied.name });
  const hint = note ? el("p", { class: "muted data-views-hint", text: note }) : null;
  const help = el("p", { class: "muted data-views-help", text: t("ui.views.help") });
  s.viewsPanel.replaceChildren(help, list, el("div", { class: "data-views-foot" }, save, hint));
}

/**
 * Make the row of a view: its name applies it, then Rename and Delete.
 * @param {Object} s - the state of the page.
 * @param {Object} view - the view.
 * @returns {HTMLElement} the row.
 */
function viewRow(s, view) {
  const current = view.id === s.viewId;
  const apply = el("button", { type: "button", class: "popover-item data-views-apply", "aria-current": current ? "true" : null }, current ? icon("check") : null, el("span", { class: "data-views-name", text: view.name }));
  apply.addEventListener("click", () => applyView(s, view));
  const rename = el("button", { type: "button", class: "btn btn-icon btn-ghost btn-sm popover-item", "aria-label": t("ui.views.rename", { name: view.name }), title: t("ui.views.rename", { name: view.name }) }, icon("edit"));
  rename.addEventListener("click", () => askName(s, view));
  const remove = el("button", { type: "button", class: "btn btn-icon btn-ghost btn-sm popover-item", "aria-label": t("ui.views.delete", { name: view.name }), title: t("ui.views.delete", { name: view.name }) }, icon("trash"));
  remove.addEventListener("click", () => deleteView(s, view));
  return el("li", { class: "data-views-row" }, apply, rename, remove);
}

/**
 * Ask for a name: to save the filters of the page as a new view, or to rename a view.
 * @param {Object} s - the state of the page.
 * @param {Object|null} view - the view to rename, or null to save a new one.
 */
function askName(s, view) {
  s.viewsPopover.close(false);
  const input = el("input", { type: "text", class: "input", value: view?.name ?? "", maxlength: String(VIEW_NAME_MAX), "aria-label": t("ui.views.name") });
  const failure = el("p", { class: "field-error", role: "alert" });
  const body = el("div", { class: "form" }, el("label", {}, el("span", { text: t("ui.views.name") }), input), failure);
  input.addEventListener("keydown", confirmOnEnter);
  openDialog({
    title: view ? t("ui.views.rename_title") : t("ui.views.save_title"),
    body,
    initialFocus: "input",
    actions: [{ label: view ? t("ui.views.rename_save") : t("ui.views.save_button"), kind: "primary", onClick: () => sendName(s, view, input.value, failure) }],
  });
}

/**
 * Send a name: save a new view (it becomes the view applied) or rename one.
 * @param {Object} s - the state of the page.
 * @param {Object|null} view - the view to rename, or null to save a new one.
 * @param {string} name - the name typed.
 * @param {HTMLElement} failure - where a refusal is written.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function sendName(s, view, name, failure) {
  const path = view ? `${viewsPath(s.project.id)}/${view.id}` : viewsPath(s.project.id);
  const body = view ? { name } : { name, filter: filterOfPage(s) };
  let saved;
  try {
    saved = await api(path, { method: view ? "PATCH" : "POST", body, quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    failure.textContent = errorText(error);
    return false;
  }
  if (!view) {
    s.viewId = saved.id;
  }
  showToast(t(view ? "ui.views.renamed" : "ui.views.saved", { name: saved.name }), { kind: "ok" });
  await readViews(s);
  paint(s);
  return undefined;
}

/**
 * Delete a view and offer to undo it for a few seconds (the images and their tags are never touched).
 * @param {Object} s - the state of the page.
 * @param {Object} view - the view.
 * @returns {Promise<void>} resolves when deleted.
 */
async function deleteView(s, view) {
  try {
    await api(`${viewsPath(s.project.id)}/${view.id}`, { method: "DELETE" });
  } catch {
    return;  // the toast of `api` says why
  }
  s.viewsPopover.close(true);
  showToast(t("ui.views.deleted", { name: view.name }), { kind: "ok", actionLabel: t("ui.views.undo"), timeout: UNDO_MS, onAction: () => undoDelete(s, view) });
  await readViews(s);
  paint(s);
}

/**
 * Save a deleted view again, with its name and filters.
 * @param {Object} s - the state of the page.
 * @param {Object} view - the view as it was.
 * @returns {Promise<void>} resolves when saved.
 */
async function undoDelete(s, view) {
  try {
    await api(viewsPath(s.project.id), { method: "POST", body: { name: view.name, filter: view.filter } });
  } catch {
    return;  // the toast of `api` says why
  }
  await readViews(s);
  paint(s);
}
