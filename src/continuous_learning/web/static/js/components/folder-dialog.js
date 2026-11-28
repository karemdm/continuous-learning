/**
 * The "Import a folder" dialog: one field with the path of a folder on the computer where the app runs.
 *
 * The browser cannot read a folder path by itself, so the person types or pastes it and the server reads the
 * folder from its own disk (nothing is uploaded). A path the server refuses (`folder_not_found`,
 * `folder_not_readable`) is written under the field, and the dialog stays open so the path can be fixed.
 * @module components/folder-dialog
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";

const STORAGE_KEY = "import_folder";

/**
 * Open the dialog.
 * @param {string} projectId - the project that receives the images.
 * @param {Function} onStarted - called with the queued job (as the API gave it) after the dialog closed.
 */
export function folderDialog(projectId, onStarted) {
  const input = el("input", {
    class: "input",
    id: "folder-path",
    type: "text",
    autocomplete: "off",
    spellcheck: "false",
    autocapitalize: "off",
    placeholder: t("ui.data.folder.placeholder"),
    value: readSetting(STORAGE_KEY, ""),
    "aria-describedby": "folder-help folder-error",
  });
  const error = el("p", { class: "field-error", id: "folder-error", role: "alert" });
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.data.folder.intro") }),
    el("div", { class: "field" }, el("label", { class: "field-label", for: "folder-path", text: t("ui.data.folder.label") }), input, error),
    el("p", { class: "muted", id: "folder-help", text: t("ui.data.folder.help") }),
  );
  /** @type {{close: Function}} */
  let dialog = null;

  /**
   * Ask the server to import the folder.
   * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the server refused the path.
   */
  async function start() {
    error.textContent = "";
    input.removeAttribute("aria-invalid");
    const path = input.value.trim();
    if (path === "") {
      error.textContent = t("ui.data.folder.empty");
      input.setAttribute("aria-invalid", "true");
      input.focus();
      return false;
    }
    try {
      const job = await api(`/api/projects/${projectId}/images/import-folder`, { method: "POST", body: { path }, quiet: true });
      writeSetting(STORAGE_KEY, path);
      window.setTimeout(() => onStarted(job), 0);
      return undefined;
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      error.textContent = errorText(failure);
      input.setAttribute("aria-invalid", "true");
      input.focus();
      return false;
    }
  }

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      start().then((keepOpen) => {
        if (keepOpen !== false) {
          dialog.close();
        }
      });
    }
  });
  dialog = openDialog({
    title: t("ui.data.folder.title"),
    body,
    initialFocus: "#folder-path",
    actions: [{ label: t("ui.data.folder.start"), kind: "primary", onClick: start }],
  });
}
