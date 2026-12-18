/**
 * The Trash of the Data page: the images moved to the trash of the project, with what the person can do with the
 * ticked ones (restore, delete for good); "Select all" ticks every image, so deleting them all empties the trash. A
 * trashed image keeps its labels and suggestions until it is deleted for good. The server refuses every change while
 * a job uses the project.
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
  view.all = el("input", { type: "checkbox", class: "trash-all-box" });
  view.all.addEventListener("change", () => chooseAll(view, view.all.checked));
  view.allRow = el("label", { class: "trash-all", hidden: true }, view.all, el("span", { text: t("ui.data.trash.select_all") }));
  view.body = el("div", { class: "form" }, el("p", { class: "muted", text: t("ui.data.trash.help") }), view.summary, view.allRow, view.list, view.failure);
  showTrash(view);
  await read(view);
}

/**
 * Show the Trash button of the empty state only while the trash of the project holds images (they stay reachable
 * after every image went to the trash). Reads once at a time; a failed read hides the button.
 * @param {Object} s - the state of the Data page.
 * @returns {Promise<void>} resolves when the button is up to date.
 */
export async function paintEmptyTrash(s) {
  if (s.emptyTrashReading) {
    return;
  }
  s.emptyTrashReading = true;
  let any = false;
  try {
    const answer = await api(`/api/projects/${s.project.id}/images/trash?limit=1`, { quiet: true });
    any = answer.total > 0;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  } finally {
    s.emptyTrashReading = false;
  }
  s.q("#data-empty-trash").hidden = !any;
}

/**
 * Show the dialog of the trash (again, after the confirmation closed it).
 * @param {Object} view - the state of the dialog.
 */
function showTrash(view) {
  view.dialog = openDialog({
    title: t("ui.data.trash.title"),
    body: view.body,
    actions: [
      { label: t("ui.data.trash.delete"), kind: "danger", onClick: () => confirmDelete(view) },
      { label: t("ui.data.trash.restore"), kind: "primary", onClick: () => change(view, "restore", { ids: [...view.chosen] }, "ui.data.trash.restored", true) },
    ],
  });
  paintButtons(view);
}

/**
 * Enable "Delete selected for good" and "Restore selected" only while an image is ticked, and hide them while the
 * trash is empty (there is nothing to act on).
 * @param {Object} view - the state of the dialog.
 */
function paintButtons(view) {
  for (const button of view.dialog?.element.querySelectorAll(".dialog-foot .btn-danger, .dialog-foot .btn-primary") ?? []) {
    button.hidden = view.total === 0;
    button.disabled = view.chosen.size === 0;
  }
}

/**
 * Ask before deleting for good: say how many images go and that it cannot be undone. Cancel has the focus. The
 * dialog of the trash comes back when this one closes, with the ticks kept.
 * @param {Object} view - the state of the dialog.
 * @returns {boolean} false: the dialog of the trash stays as it is until the confirmation opens.
 */
function confirmDelete(view) {
  view.failure.textContent = "";
  if (view.chosen.size === 0) {
    view.failure.textContent = t("ui.data.trash.choose");
    return false;
  }
  const body = deleteBody(view);
  const count = body.ids ? body.ids.length : view.total;
  const text = el("div", {}, el("p", { text: t("ui.data.trash.confirm.what", { count }) }), el("p", { class: "muted", text: t("ui.trash.confirm.final") }));
  const dialog = openDialog({
    title: t("ui.data.trash.confirm.title", { count }),
    body: text,
    onClose: () => showTrash(view),
    actions: [{ label: t("ui.trash.delete"), kind: "danger", onClick: () => change(view, "empty", body, "ui.data.trash.emptied").then(() => undefined) }],
  });
  dialog.element.querySelector(".dialog-foot button")?.focus();
  return false;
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
 * Tick every image of the trash shown, or none.
 * @param {Object} view - the state of the dialog.
 * @param {boolean} on - true to tick them all.
 */
function chooseAll(view, on) {
  view.chosen = new Set(on ? view.items.map((item) => item.id) : []);
  draw(view);
}

/**
 * Tick or untick one image, and paint the count and "Select all" again.
 * @param {Object} view - the state of the dialog.
 * @param {string} id - the image.
 * @param {boolean} on - true to tick it.
 */
function chooseOne(view, id, on) {
  view.chosen[on ? "add" : "delete"](id);
  paintChoice(view);
}

/**
 * Give the body of "Delete selected for good": the ticked ids, or nothing (the whole trash) when every image is
 * ticked, so the images the dialog does not list go too.
 * @param {Object} view - the state of the dialog.
 * @returns {{ids?: string[]}} the JSON body of `images/trash/empty`.
 */
export function deleteBody(view) {
  const every = view.items.length > 0 && view.items.every((item) => view.chosen.has(item.id));
  return every ? {} : { ids: [...view.chosen] };
}

/**
 * Write the summary line (how many images, how many ticked) and the state of "Select all".
 * @param {Object} view - the state of the dialog.
 */
function paintChoice(view) {
  const count = view.total === 0 ? t("ui.data.trash.none") : t("ui.data.trash.count", { count: view.total });
  const picked = view.chosen.size === 0 ? "" : ` ${t("ui.data.trash.selected", { count: view.chosen.size })}`;
  view.summary.textContent = count + picked;
  view.allRow.hidden = view.items.length === 0;
  view.all.checked = view.items.length > 0 && view.chosen.size === view.items.length;
  view.all.indeterminate = view.chosen.size > 0 && view.chosen.size < view.items.length;
  paintButtons(view);
  window.setTimeout(() => paintButtons(view), 0);  // after the dialog gave the button back its state
}

/**
 * Draw the grid, the summary line and "Select all".
 * @param {Object} view - the state of the dialog.
 */
function draw(view) {
  clear(view.list);
  for (const item of view.items) {
    const box = el("input", { type: "checkbox", checked: view.chosen.has(item.id), "aria-label": item.name });
    box.addEventListener("change", () => chooseOne(view, item.id, box.checked));
    view.list.append(el("li", { class: "trash-item" }, el("label", {}, box, el("img", { src: `/api/images/${item.id}/thumb`, alt: "", loading: "lazy", decoding: "async" }), el("span", { class: "trash-name", text: item.name }))));
  }
  paintChoice(view);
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
