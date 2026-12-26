/**
 * The "Import a folder" dialog: one field with the path of a folder on the computer where the app runs.
 *
 * The browser cannot read a folder path by itself, so the person types or pastes it, or picks it with the Browse
 * button (the in-app picker of `path-picker.js`), and the server reads the folder from its own disk (nothing is
 * uploaded). A path the server refuses (`folder_not_found`,
 * `folder_not_readable`) is written under the field, and the dialog stays open so the path can be fixed.
 * A checkbox, on by default and remembered, asks the server to keep segmentation masks next to their photos
 * with the photos instead of importing them as images; a project without masks is not asked and the masks are
 * kept apart all the same, as the command line does. The new images make a task: the name (a suggestion is
 * filled in) and the images per job are asked here too.
 * @module components/folder-dialog
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { createFolderHint } from "./folder-hint.js";
import { createPathPicker } from "./path-picker.js";
import { createTaskFields } from "./task-fields.js";

const STORAGE_KEY = "import_folder";
/** The remembered choice "read the masks of the folder", shared by the folder, labeled and add-files dialogs. */
export const MASKS_KEY = "import_folder_masks";

/** How to copy the path of a folder on each system, the system of the browser shown first. */
const COPY_TEXTS = { windows: "ui.data.folder.copy.windows", mac: "ui.data.folder.copy.mac", linux: "ui.data.folder.copy.linux" };

/**
 * Tell the system the browser runs on, to say first how to copy a path there.
 * @param {Navigator} agent - the browser (`userAgentData`, `platform`, `userAgent`).
 * @returns {"windows"|"mac"|"linux"} the system; Linux for any other.
 */
export function browserSystem(agent) {
  const name = agent.userAgentData?.platform || agent.platform || agent.userAgent || "";
  if (/mac|iphone|ipad/i.test(name)) {
    return "mac";
  }
  return /win/i.test(name) ? "windows" : "linux";
}

/**
 * Build the help under the path: how to copy a path on the system of the browser, the other systems folded.
 * @param {string} system - the system shown first (see `browserSystem`).
 * @returns {HTMLElement[]} the help paragraph and the folded steps of the other systems.
 */
export function folderHelp(system) {
  const words = `${t("ui.data.folder.help")} ${t(COPY_TEXTS[system])} ${t("ui.data.folder.files")}`;
  const others = Object.keys(COPY_TEXTS).filter((item) => item !== system);
  return [
    el("p", { class: "muted", id: "folder-help", text: words }),
    el("details", { class: "folder-systems" }, el("summary", { text: t("ui.data.folder.copy.others") }), ...others.map((item) => el("p", { class: "muted", text: t(COPY_TEXTS[item]) }))),
  ];
}

/**
 * Close the dialog and, after it has closed, open another.

 * @param {Function} close - closes this dialog.
 * @param {Function} open - opens the next one.
 */
function closeThenOpen(close, open) {
  close();
  window.setTimeout(open, 0);
}

/**
 * Ask the server to import the folder.
 * @param {Object} form - the dialog: `projectId`, `offerMasks`, the `input`, `error` and `masks` elements, the task
 *   `fields`, the folder `warning` and `onStarted` (see `folderDialog`).
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the server refused the path.
 */
async function startImport({ projectId, offerMasks, input, error, masks, fields, warning, onStarted }) {
  error.textContent = "";
  input.removeAttribute("aria-invalid");
  const path = input.value.trim();
  if (path === "") {
    error.textContent = t("ui.data.folder.empty");
    input.setAttribute("aria-invalid", "true");
    input.focus();
    return false;
  }
  if (!fields.validate()) {
    return false;
  }
  try {
    const job = await api(`/api/projects/${projectId}/images/import-folder`, {
      method: "POST",
      body: { path, detect_masks: !offerMasks || masks.checked, confirmed: warning.confirmed(path), ...fields.values() },
      quiet: true,
    });
    fields.remember();
    writeSetting(STORAGE_KEY, path);
    if (offerMasks) {
      writeSetting(MASKS_KEY, masks.checked ? "on" : "off");
    }
    window.setTimeout(() => onStarted(job), 0);
    return undefined;
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    if (fields.showError(failure, errorText(failure))) {
      return false;
    }
    error.textContent = errorText(failure);
    warning.note(failure, path);
    input.setAttribute("aria-invalid", "true");
    input.focus();
    return false;
  }
}

/**
 * Open the dialog.
 * @param {string} projectId - the project that receives the images.
 * @param {Array<{name: string}>} tasks - the tasks of the project (for the suggested name and the name check).
 * @param {Function} onStarted - called with the queued job (as the API gave it) after the dialog closed.
 * @param {boolean} [offerMasks=true] - offer the segmentation masks option (a project of boxes has none).
 * @param {Function|null} [openLabeled=null] - opens the labeled import; the dialog hints at it when the folder has
 *   one subfolder per class.
 */
export function folderDialog(projectId, tasks, onStarted, offerMasks = true, openLabeled = null) {
  const fields = createTaskFields({ projectId, tasks, idPrefix: "folder-task" });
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
  const picker = createPathPicker({ input, id: "folder-picker" });
  const hint = openLabeled === null ? null : createFolderHint({ input, onLabeled: () => closeThenOpen(() => dialog.close(), openLabeled) });
  const error = el("p", { class: "field-error", id: "folder-error", role: "alert" });
  const masks = el("input", { type: "checkbox", id: "folder-masks", "aria-describedby": "folder-masks-help" });
  masks.checked = readSetting(MASKS_KEY, "on") !== "off";
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.data.folder.intro") }),
    el("div", { class: "field" }, el("label", { class: "field-label", for: "folder-path", text: t("ui.data.folder.label") }), picker.row, picker.panel, error, hint?.element),
    ...folderHelp(browserSystem(navigator)),
    ...(offerMasks ? [el("label", { class: "check", for: "folder-masks" }, masks, el("span", { text: t("ui.data.folder.masks") })), el("p", { class: "muted", id: "folder-masks-help", text: t("ui.data.folder.masks_help") })] : []),
    fields.element,
  );
  const warning = createFolderWarning();
  /** @type {{close: Function}} */
  let dialog = null;

  const form = { projectId, offerMasks, input, error, masks, fields, warning, onStarted };
  const start = () => startImport(form);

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
