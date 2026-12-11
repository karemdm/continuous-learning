/**
 * The Trash of the Data page: the images moved to the trash of the project, with what the person can do with them
 * (restore, delete for good, empty the trash). A trashed image keeps its labels and suggestions until it is deleted
 * for good. The server refuses every change while a job uses the project.
 * @module components/data/data-trash
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { clear, el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";

/**
 * Open the Trash dialog.
 * @param {Object} s - the state of the Data page.
 * @param {Function} onChanged - called after images came back, so the page reads its lists again.
 * @returns {Promise<void>} resolves when the dialog is open.
 */
export async function openTrash(s, onChanged) {
  const view = { project: s.project, onChanged, chosen: new Set(), items: [], total: 0 };
  view.list = el("ul", { class: "trash-grid", "data-trash-list": "" });
  view.summary = el("p", { class: "muted", role: "status" });
  view.failure = el("p", { class: "field-error", role: "alert" });
  const body = el("div", { class: "form" }, el("p", { class: "muted", text: t("ui.data.trash.help") }), view.summary, view.list, view.failure);
  openDialog({
    title: t("ui.data.trash.title"),
    body,
    actions: [
      { label: t("ui.data.trash.empty"), kind: "danger", onClick: () => change(view, "empty", {}, "ui.data.trash.emptied") },
      { label: t("ui.data.trash.delete"), kind: "danger", onClick: () => change(view, "empty", { ids: [...view.chosen] }, "ui.data.trash.emptied", true) },
      { label: t("ui.data.trash.restore"), kind: "primary", onClick: () => change(view, "restore", { ids: [...view.chosen] }, "ui.data.trash.restored", true) },
    ],
  });
  await read(view);
}

/**
 * Read the trash again and draw it.
 * @param {Object} view - the state of the dialog.
 * @returns {Promise<void>} resolves when drawn.
 */
async function read(view) {
  try {
    const answer = await api(`/api/projects/${view.project.id}/images/trash?limit=500`, { quiet: true });
    view.items = answer.items;
    view.total = answer.total;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    view.failure.textContent = errorText(error);
    return;
  }
  view.chosen = new Set([...view.chosen].filter((id) => view.items.some((item) => item.id === id)));
  draw(view);
}

/**
 * Draw the grid and the summary line.
 * @param {Object} view - the state of the dialog.
 */
function draw(view) {
  view.summary.textContent = view.total === 0 ? t("ui.data.trash.none") : t("ui.data.trash.count", { count: view.total });
  clear(view.list);
  for (const item of view.items) {
    const box = el("input", { type: "checkbox", checked: view.chosen.has(item.id), "aria-label": item.name });
    box.addEventListener("change", () => {
      view.chosen[box.checked ? "add" : "delete"](item.id);
    });
    view.list.append(el("li", { class: "trash-item" }, el("label", {}, box, el("img", { src: `/api/images/${item.id}/thumb`, alt: "", loading: "lazy", decoding: "async" }), el("span", { class: "trash-name", text: item.name }))));
  }
}

/**
 * Restore or delete images of the trash, then read it again.
 * @param {Object} view - the state of the dialog.
 * @param {string} action - `restore` or `empty` (the routes under `images/trash`).
 * @param {Object} body - the JSON body.
 * @param {string} doneKey - the toast text key (it counts the images).
 * @param {boolean} [needsChoice] - whether images must be ticked first.
 * @returns {Promise<boolean>} always false: the dialog stays open and shows the new state.
 */
async function change(view, action, body, doneKey, needsChoice = false) {
  view.failure.textContent = "";
  if (needsChoice && view.chosen.size === 0) {
    view.failure.textContent = t("ui.data.trash.choose");
    return false;
  }
  try {
    const answer = await api(`/api/projects/${view.project.id}/images/trash/${action}`, { method: "POST", body, quiet: true });
    showToast(t(doneKey, { count: answer.ids.length }), { kind: "ok" });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    view.failure.textContent = errorText(error);
    return false;
  }
  view.chosen.clear();
  await read(view);
  view.onChanged();
  return false;
}
