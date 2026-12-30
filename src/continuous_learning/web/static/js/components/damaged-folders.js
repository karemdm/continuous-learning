/**
 * The folders of the workspace that cannot be opened as projects, on the Projects page: each names the file
 * that cannot be read and offers to move the folder to the workspace trash (a copy stays on disk).
 * @module components/damaged-folders
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";

/** Text of each reason a folder of the workspace is not a project (codes of the API). */
const DAMAGED_REASONS = {
  damaged_file: "ui.projects.damaged.damaged_file",
  unsupported_format_version: "ui.projects.damaged.unsupported_format_version",
};

/**
 * Move a damaged folder to the trash.
 * @param {{id: string}} item - the folder.
 * @param {HTMLElement} general - where a refusal of the API is written.
 * @param {Function} onTrashed - called after the folder left the list.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused it.
 */
async function moveToTrash(item, general, onTrashed) {
  try {
    await api(`/api/projects/${item.id}`, { method: "DELETE", quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    general.textContent = errorText(error);
    return false;
  }
  showToast(t("ui.projects.damaged.trashed", { id: item.id }), { kind: "ok" });
  window.setTimeout(onTrashed, 0);
  return undefined;
}

/**
 * Ask before moving a damaged folder to the trash, then move it.
 * @param {{id: string}} item - the folder.
 * @param {Function} onTrashed - called after the folder left the list.
 */
export function trashDialog(item, onTrashed) {
  const general = el("p", { class: "field-error", role: "alert" });
  const body = el("div", { class: "form" }, el("p", { text: t("ui.projects.damaged.trash_body", { id: item.id }) }), general);
  openDialog({
    title: t("ui.projects.damaged.trash_title", { id: item.id }),
    body,
    actions: [{ label: t("ui.projects.damaged.trash"), kind: "danger", onClick: () => moveToTrash(item, general, onTrashed) }],
  });
}

/**
 * Build the line of one damaged folder.
 * @param {{id: string, code: string, file: string}} item - the folder, its reason and the file that cannot be read.
 * @param {Function} onTrashed - called after the folder was moved to the trash.
 * @returns {HTMLLIElement} the line.
 */
export function damagedItem(item, onTrashed) {
  const reason = DAMAGED_REASONS[item.code] ?? "ui.projects.damaged.other";
  return el(
    "li",
    { class: "damaged-item" },
    el("code", { text: item.id }),
    ": ",
    el("span", { text: t(reason, { file: item.file }) }),
    " ",
    el("button", {
      type: "button",
      class: "btn btn-secondary btn-sm",
      text: t("ui.projects.damaged.trash"),
      onclick: () => trashDialog(item, onTrashed),
    }),
  );
}
