/**
 * The Trash tab of the application settings (`#/settings/trash`): the deleted projects with their name and the date
 * they were deleted, each with Restore and Delete for good, and Empty the trash. Deleting for good (one or all) also
 * deletes the image files no project lists any more, asks first and is refused by the server while a job runs;
 * restoring needs no job to stop. The tab shows how many projects the trash holds. Nothing here shows a size.
 * @module components/trash-page
 */

import { ApiError, api, errorText, quietly, reasonText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { clear, el } from "../shell/dom.js";
import { formatDate, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { SHOWN_EVENT } from "./settings-sections.js";

/**
 * Ask before deleting for good, then call the server; a refusal stays in the dialog.
 * @param {Object} options - what to confirm.
 * @param {string} options.title - the dialog title.
 * @param {string} options.what - what goes.
 * @param {string} options.label - the confirm button.
 * @param {Function} options.send - sends the request.
 * @param {string} options.done - the text of the toast after it worked.
 * @param {Function} options.reload - read the list again.
 */
function confirmDelete({ title, what, label, send, done, reload }) {
  const error = el("p", { class: "field-error", role: "alert" });
  const body = el("div", {}, el("p", { text: what }), el("p", { class: "muted", text: t("ui.trash.confirm.final") }), error);
  openDialog({ title, body, actions: [{ label, kind: "danger", onClick: () => sendDelete(send, error, done, reload) }] });
}

/**
 * Send a delete for good and say how it went.
 * @param {Function} send - sends the request.
 * @param {HTMLElement} error - the line of the dialog that shows a refusal.
 * @param {string} done - the text of the toast after it worked.
 * @param {Function} reload - read the list again.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function sendDelete(send, error, done, reload) {
  try {
    await send();
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    error.textContent = errorText(failure);
    return false;
  }
  showToast(done, { kind: "ok" });
  reload();
  return undefined;
}

/**
 * Put a deleted project back in the list.
 * @param {{id: string, name: string}} item - the copy in the trash.
 * @param {Function} reload - read the list again.
 * @returns {Promise<void>} resolves when done.
 */
async function restore(item, reload) {
  try {
    const project = await api(`/api/trash/${encodeURIComponent(item.id)}/restore`, { method: "POST", body: {}, quiet: true });
    showToast(t("ui.trash.restored", { name: project.name }), { kind: "ok" });
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    showToast(errorText(failure), { kind: "error" });
  }
  reload();
}

/**
 * Build the line of one deleted project.
 * @param {{id: string, name: string, deleted_at: string}} item - the copy in the trash.
 * @param {boolean} busy - whether a job runs (Delete for good stays off).
 * @param {Function} reload - read the list again.
 * @returns {HTMLElement} the `<li>`.
 */
function trashRow(item, busy, reload) {
  const restoreButton = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-trash": "restore",
    "aria-label": t("ui.trash.restore_named", { name: item.name }),
    text: t("ui.trash.restore"),
    onclick: () => restore(item, reload),
  });
  const deleteButton = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-trash": "delete",
    "aria-label": t("ui.trash.delete_named", { name: item.name }),
    text: t("ui.trash.delete"),
    disabled: busy,
    onclick: () =>
      confirmDelete({
        title: t("ui.trash.confirm.one_title", { name: item.name }),
        what: t("ui.trash.confirm.one_what", { name: item.name }),
        label: t("ui.trash.delete"),
        send: () => api(`/api/trash/${encodeURIComponent(item.id)}`, { method: "DELETE", quiet: true }),
        done: t("ui.trash.deleted", { name: item.name }),
        reload,
      }),
  });
  return el(
    "li",
    { class: "storage-row", "data-trash-item": item.id },
    el("span", { class: "storage-name" }, el("span", { text: item.name })),
    el("span", { class: "storage-detail", text: t("ui.trash.deleted_at", { date: formatDate(item.deleted_at) }) }),
    el("span", { class: "env-actions" }, restoreButton, deleteButton),
  );
}

/**
 * Build the Empty the trash button.
 * @param {number} count - how many projects the trash holds.
 * @param {boolean} busy - whether a job runs.
 * @param {Function} reload - read the list again.
 * @returns {HTMLElement} the button.
 */
function emptyButton(count, busy, reload) {
  return el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-trash": "empty",
    text: t("ui.trash.empty"),
    disabled: busy || count === 0,
    onclick: () =>
      confirmDelete({
        title: t("ui.trash.confirm.all_title"),
        what: t(count === 1 ? "ui.trash.confirm.all_what.one" : "ui.trash.confirm.all_what.other", { count }),
        label: t("ui.trash.empty"),
        send: () => api("/api/storage/trash/clear", { method: "POST", body: {}, quiet: true }),
        done: t("ui.trash.emptied"),
        reload,
      }),
  });
}

/**
 * Write the number of projects in the Trash on the tab's badge (hidden when it is empty).
 * @param {Element|null} page - the Settings page.
 * @param {number} count - the projects in the Trash.
 */
function paintTrashCount(page, count) {
  const badge = page?.querySelector("[data-trash-count]");
  if (badge) {
    badge.textContent = formatNumber(count);
    badge.hidden = count === 0;
  }
}

/**
 * Show a link to the trash on the "Project not found" page when the project is in it (it was deleted, not mistyped).
 * @param {HTMLElement} link - the hidden link of the page.
 * @param {string} projectId - the project id of the address.
 * @returns {Promise<void>} resolves when the link is shown, or when there is nothing to show.
 */
export async function offerTrash(link, projectId) {
  const trash = await quietly(api("/api/trash", { quiet: true }));
  link.hidden = !trash?.projects.some((item) => item.project_id === projectId);
}

/**
 * Put the number of projects in the Trash on its tab at once, without drawing the tab (it is left as it was when
 * the list cannot be read).
 * @param {HTMLElement} page - the Settings page.
 * @returns {Promise<void>} resolves when the badge is written.
 */
export async function showTrashCount(page) {
  try {
    const trash = await api("/api/trash", { quiet: true });
    paintTrashCount(page, trash.projects.length);
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
  }
}

/**
 * Fill the Trash tab of the Settings page and follow the language.
 * @param {HTMLElement} page - the page.
 * @param {AbortSignal} signal - aborting it (the page is left) stops the tab following the language.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function showTrash(page, signal) {
  const state = { body: page.querySelector("[data-trash-body]") };
  document.addEventListener("cl:language", () => drawTrash(state.body), { signal });
  state.body.closest("[data-settings-panel]")?.addEventListener(SHOWN_EVENT, () => drawTrash(state.body));  // Storage may have emptied it
  await drawTrash(state.body);
}

/**
 * Read the list and the queue and draw them.
 * @param {HTMLElement} body - the body of the card.
 * @returns {Promise<void>} resolves when drawn.
 */
async function drawTrash(body) {
  const reload = () => drawTrash(body);
  let trash;
  let storage;
  try {
    [trash, storage] = await Promise.all([api("/api/trash", { quiet: true }), api("/api/storage", { quiet: true })]);
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    clear(body);
    body.append(el("p", { class: "field-error", role: "alert", text: errorText(failure) }));
    return;
  }
  const busy = Boolean(storage.busy);
  const count = trash.projects.length;
  clear(body);
  if (busy) {
    body.append(el("p", { class: "notice-note", role: "status", text: t("ui.trash.busy", { reason: reasonText(storage.busy) }) }));
  }
  paintTrashCount(body.closest(".view-page"), count);
  const summary = count === 0 ? t("ui.trash.none") : t(count === 1 ? "ui.trash.count.one" : "ui.trash.count.other", { count });
  body.append(
    el("div", { class: "storage-head" }, el("p", { class: count === 0 ? "storage-empty" : "storage-total", text: summary }), emptyButton(count, busy, reload)),
    el("ul", { class: "storage-list" }, ...trash.projects.map((item) => trashRow(item, busy, reload))),
  );
}
