/**
 * Import a labelled dataset: images that come with their classes, from class folders (ImageFolder) or from a
 * CSV. Two dialogs, each with the usual visible Close.
 *
 * 1. *Source*: the kind (folders or CSV) and the path on the computer where the app runs. "Preview" reads it
 *    (nothing is copied) and goes to the second dialog.
 * 2. *Preview and mapping*: for folders the level of the folder that gives the class (the folder right under
 *    the chosen one, the parent, the grandparent...), for a CSV the file column, the class column and the
 *    delimiter; changing any of them reads the preview again. Below, the table of names with their images and
 *    what to do with each (see `labeled-mapping.js`), a note when every name shares a prefix (offered, never
 *    applied by itself), what to do when an image already has another class, and a live summary. "Import" sends
 *    the choices; the new classes are created by the server, and the import runs as any other (progress card,
 *    cancel, report). It lives in `labeled-preview.js`.
 * @module components/labeled-dialog
 */

import { ApiError, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { offersMasks } from "../shell/types.js";
import { MASKS_KEY } from "./folder-dialog.js";
import { createPathPicker } from "./path-picker.js";
import { openPreview, requestPreview } from "./labeled-preview.js";

const PATH_KEYS = { folder: "labeled_folder", csv: "labeled_csv" };  // + ":<project id>": each project keeps its own
const KIND_KEY = "labeled_kind";
const KIND_TEXT = { folder: "ui.labeled.kind.folder", csv: "ui.labeled.kind.csv" };
const PATH_TEXT = { folder: "ui.labeled.path.folder", csv: "ui.labeled.path.csv" };
const PLACEHOLDER_TEXT = { folder: "ui.labeled.placeholder.folder", csv: "ui.labeled.placeholder.csv" };
const SOURCE_HELP = { folder: "ui.labeled.source_help.folder", csv: "ui.labeled.source_help.csv" };
const EMPTY_TEXT = { folder: "ui.labeled.empty.folder", csv: "ui.labeled.empty.csv" };

/**
 * Show the texts of the kind chosen.
 * @param {Object} form - the state and the fields of the dialog.
 */
function paintKind(form) {
  const { project, state, path, picker, label, help, masksRow } = form;
  label.textContent = t(PATH_TEXT[state.kind]);
  path.setAttribute("placeholder", t(PLACEHOLDER_TEXT[state.kind]));
  path.value = readSetting(`${PATH_KEYS[state.kind]}:${project.id}`, "") ?? "";
  picker.setMode(state.kind);
  help.textContent = t(SOURCE_HELP[state.kind]);
  masksRow.hidden = state.kind !== "folder" || !offersMasks(project);
}

/**
 * Read the preview and open the second dialog.
 * @param {Object} form - the state and the fields of the dialog.
 * @returns {Promise<boolean|undefined>} false (keeps this dialog open) when the server refused the source.
 */
async function preview(form) {
  const { project, onStarted, tasks, state, warning, path, error, masks, status } = form;
  error.textContent = "";
  path.removeAttribute("aria-invalid");
  const typed = path.value.trim();
  if (typed === "") {
    error.textContent = t(EMPTY_TEXT[state.kind]);
    path.setAttribute("aria-invalid", "true");
    path.focus();
    return false;
  }
  const next = { ...state, path: typed, detectMasks: masks.checked, stripPrefix: false, anchor: null, level: null, confirmed: warning.confirmed(typed) };
  status.textContent = t("ui.labeled.reading");
  try {
    const data = await requestPreview(project.id, next);
    writeSetting(`${PATH_KEYS[next.kind]}:${project.id}`, typed);
    writeSetting(KIND_KEY, next.kind);
    if (offersMasks(project)) {
      writeSetting(MASKS_KEY, next.detectMasks ? "on" : "off");
    }
    window.setTimeout(() => openPreview(project, next, data, onStarted, tasks), 0);
    return undefined;
  } catch (failure) {
    status.textContent = "";
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    error.textContent = errorText(failure);
    warning.note(failure, typed);
    path.setAttribute("aria-invalid", "true");
    path.focus();
    return false;
  }
}

/**
 * Open the first dialog: the kind of source and its path.
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project that receives the images and
 *   the annotation type the labels go to.
 * @param {Function} onStarted - called with the queued job after the dialogs closed.
 * @param {Object} [previous] - the settings to show again (when coming back from the preview).
 * @param {Array<{name: string}>} [tasks] - the tasks of the project (the images go to a new one).
 */
export function openLabeledImport(project, onStarted, previous = null, tasks = []) {
  const state = previous ?? {
    type: project.type,
    kind: readSetting(KIND_KEY, "folder") === "csv" ? "csv" : "folder",
    path: "",
    detectMasks: !offersMasks(project) || readSetting(MASKS_KEY, "on") !== "off",  // not asked: masks stay apart
    stripPrefix: false,
  };
  state.path = readSetting(`${PATH_KEYS[state.kind]}:${project.id}`, "") ?? "";
  const warning = createFolderWarning();
  const kinds = ["folder", "csv"].map((kind) => {
    const input = el("input", { type: "radio", name: "labeled-kind", id: `labeled-kind-${kind}`, value: kind });
    input.checked = state.kind === kind;
    return { kind, input, label: el("label", { class: "check", for: input.id }, input, el("span", { text: t(KIND_TEXT[kind]) })) };
  });
  const path = el("input", { class: "input", id: "labeled-path", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", "aria-describedby": "labeled-help labeled-error" });
  const picker = createPathPicker({ input: path, id: "labeled-picker", mode: state.kind, types: ["images"] });
  const label = el("label", { class: "field-label", for: "labeled-path" });
  const help = el("p", { class: "muted", id: "labeled-help" });
  const error = el("p", { class: "field-error", id: "labeled-error", role: "alert" });
  const masks = el("input", { type: "checkbox", id: "labeled-masks" });
  masks.checked = state.detectMasks;
  const masksRow = el("label", { class: "check", for: "labeled-masks" }, masks, el("span", { text: t("ui.data.folder.masks") }));
  const status = el("p", { class: "muted", role: "status" });
  const fields = { path, picker, label, help, error, masks, masksRow, status };
  const form = { project, onStarted, tasks, state, warning, ...fields };

  for (const item of kinds) {
    item.input.addEventListener("change", () => {
      state.path = path.value;
      writeSetting(`${PATH_KEYS[state.kind]}:${project.id}`, path.value.trim());
      state.kind = item.kind;
      paintKind(form);
    });
  }
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.labeled.intro") }),
    el("div", { class: "field", role: "radiogroup", "aria-label": t("ui.labeled.kind.label") }, ...kinds.map((item) => item.label)),
    el("div", { class: "field" }, label, picker.row, error),
    help,
    masksRow,
    status,
  );
  paintKind(form);
  path.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      document.querySelector("dialog[open] .dialog-foot .btn-primary")?.click();
    }
  });
  openDialog({ title: t("ui.labeled.title"), body, initialFocus: "#labeled-path", actions: [{ label: t("ui.labeled.preview"), kind: "primary", onClick: () => preview(form) }] });
  path.select();  // the remembered path is chosen whole: typing a new one replaces it
}
