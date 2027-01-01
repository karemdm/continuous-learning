/**
 * The two dialogs of the project archive: "Export project" (a folder, and three check boxes, all off by default:
 * the images, the weights of the versions with their licences listed once the box is ticked, and the original
 * videos, counted) and "Import a
 * project" (the `.zip` file). Each field takes a typed path or the in-app picker (`path-picker.js`); a path the
 * server refuses is written under the field and the dialog stays open. The export never replaces a file: the
 * server names it after the project and picks a free name in the folder.
 * @module components/archive-dialogs
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { confirmOnEnter, openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { isBlankPath } from "../shell/field-rules.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { licenceName, localized } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { createPathPicker } from "./path-picker.js";

/** The remembered folder of the last archive (the card of an export says where the file is). */
export const ARCHIVE_FOLDER_KEY = "archive_folder";
const ARCHIVE_FILE_KEY = "archive_file";
const FOLDER_TEXTS = { label: "ui.archive.folder.label", placeholder: "ui.archive.folder.placeholder", help: "ui.archive.folder.help" };
const FILE_TEXTS = { label: "ui.archive.file.label", placeholder: "ui.archive.file.placeholder", help: "ui.archive.file.help" };

/**
 * Build a check box with its help line.
 * @param {string} id - the id of the box.
 * @param {string} label - the text of the box.
 * @param {string} help - the line under it.
 * @returns {{input: HTMLInputElement, element: HTMLElement}} the box and the block that holds it.
 */
function checkField(id, label, help) {
  const input = el("input", { type: "checkbox", id, "aria-describedby": `${id}-help` });
  const element = el("div", { class: "archive-check" }, el("label", { class: "check", for: id }, input, el("span", { text: label })), el("p", { class: "muted", id: `${id}-help`, text: help }));
  return { input, element };
}

/**
 * Write one version and its licences.
 * @param {Object} entry - `{version, family, name, licences, research_only}` as the API gives it.
 * @returns {HTMLElement} the list item.
 */
function licenceItem(entry) {
  const licences = entry.licences.length > 0 ? entry.licences.map(licenceName).join(", ") : t("ui.archive.licence_unknown");
  const line = t("ui.archive.licence_line", { version: entry.version, family: localized(entry.name) || entry.family || "–", licences });
  return el("li", {}, el("span", { text: line }), entry.research_only ? el("span", { class: "badge badge-warn", text: t("ui.archive.research_only") }) : null);
}

/**
 * Show the licences of the weights under the box once it is ticked (they are read when the dialog opens).
 * @param {Object} s - the state of the dialog.
 */
function paintLicences(s) {
  const { list, weights } = s;
  list.hidden = !weights.input.checked;
  if (s.versions === null) {
    list.replaceChildren(el("p", { class: "muted", text: t("ui.archive.weights_loading") }));
    return;
  }
  list.replaceChildren(el("h3", { class: "archive-licences-title", text: t("ui.archive.licences") }), el("ul", { class: "archive-licences" }, ...s.versions.map(licenceItem)));
}

/**
 * Take the weights the export would add: a project without any keeps the box off and says why.
 * @param {Object} s - the state of the dialog.
 * @param {Array<Object>} versions - the versions with weights.
 */
function takeVersions(s, versions) {
  s.versions = versions;
  if (versions.length === 0) {
    s.weights.input.checked = false;
    s.weights.input.disabled = true;
    s.weights.element.querySelector(".muted").textContent = t("ui.archive.weights_none");
  }
  paintLicences(s);
}

/**
 * Take the original videos the export would add: a project without any keeps the box off and says why, else the
 * line under the box says how many there are.
 * @param {{input: HTMLInputElement, element: HTMLElement}} videos - the box of the videos.
 * @param {{count: number}} found - the videos.
 */
function takeVideos(videos, found) {
  const help = videos.element.querySelector(".muted");
  if (found.count === 0) {
    videos.input.checked = false;
    videos.input.disabled = true;
    help.textContent = t("ui.archive.videos_none");
    return;
  }
  help.textContent = `${t("ui.archive.videos_help")} ${t("ui.archive.videos_count", { count: found.count })}`;
}

/**
 * Show a refusal of the server under the path field.
 * @param {{input: HTMLInputElement, error: HTMLElement}} field - the field.
 * @param {string} text - the message ("" clears it).
 */
function showFieldError(field, text) {
  field.error.textContent = text;
  if (text) {
    field.input.setAttribute("aria-invalid", "true");
    field.input.focus();
  } else {
    field.input.removeAttribute("aria-invalid");
  }
}

/**
 * Build a path field with the Browse button and the line of its error.
 * @param {Object} options - what to build.
 * @param {string} options.id - the id of the field.
 * @param {string} options.mode - "folder" or "zip".
 * @param {{label: string, placeholder: string, help: string}} options.texts - the keys of its texts.
 * @param {string} options.value - the path to start with.
 * @returns {{input: HTMLInputElement, error: HTMLElement, element: HTMLElement}} the field.
 */
function pathField({ id, mode, texts, value }) {
  const input = el("input", { class: "input", id, type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", value, placeholder: t(texts.placeholder), "aria-describedby": `${id}-help ${id}-error` });
  const picker = createPathPicker({ input, id: `${id}-picker`, mode, create: mode === "folder" });
  const error = el("p", { class: "field-error", id: `${id}-error`, role: "alert" });
  input.addEventListener("keydown", confirmOnEnter);
  input.addEventListener("input", () => showFieldError({ input, error }, ""));
  const element = el(
    "div",
    { class: "field" },
    el("label", { class: "field-label", for: id, text: t(texts.label) }),
    picker.row,
    error,
    el("p", { class: "muted", id: `${id}-help`, text: t(texts.help) }),
  );
  return { input, error, element };
}

/**
 * Ask the server to export the project.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the path is empty or refused.
 */
async function startExport(s) {
  const folder = s.field.input.value.trim();
  if (isBlankPath(folder)) {
    showFieldError(s.field, t("ui.archive.folder.empty"));
    return false;
  }
  showFieldError(s.field, "");
  try {
    const body = { folder, images: s.images.input.checked, weights: s.weights.input.checked, videos: s.videos.input.checked, confirmed: s.warning.confirmed(folder) };
    const job = await api(`/api/projects/${s.project.id}/archive`, { method: "POST", body, quiet: true });
    writeSetting(ARCHIVE_FOLDER_KEY, folder);
    window.setTimeout(() => s.onStarted(job), 0);
    return undefined;
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    s.warning.note(failure, folder);
    showFieldError(s.field, errorText(failure));
    return false;
  }
}

/**
 * Open the "Export project" dialog.
 * @param {{id: string, name: string}} project - the project.
 * @param {Function} onStarted - called with the queued job after the dialog closed.
 */
export function openArchiveExportDialog(project, onStarted) {
  const field = pathField({ id: "archive-folder", mode: "folder", texts: FOLDER_TEXTS, value: readSetting(ARCHIVE_FOLDER_KEY, "") });
  const images = checkField("archive-images", t("ui.archive.images"), t("ui.archive.images_help"));
  const weights = checkField("archive-weights", t("ui.archive.weights"), t("ui.archive.weights_help"));
  const videos = checkField("archive-videos", t("ui.archive.videos"), t("ui.archive.videos_help"));
  const list = el("div", { class: "archive-licences-box", "aria-live": "polite", hidden: true });
  const s = { project, onStarted, field, images, weights, videos, list, versions: null, warning: createFolderWarning() };
  weights.input.addEventListener("change", () => paintLicences(s));
  weights.element.append(list);
  const body = el("div", { class: "form" }, el("p", { text: t("ui.archive.export.intro", { name: project.name }) }), field.element, images.element, weights.element, videos.element);
  openDialog({ title: t("ui.archive.export.title"), body, initialFocus: "#archive-folder", actions: [{ label: t("ui.export.start"), kind: "primary", onClick: () => startExport(s) }] });
  api(`/api/projects/${project.id}/archive/weights`, { quiet: true }).then((answer) => takeVersions(s, answer.versions), () => takeVersions(s, []));
  api(`/api/projects/${project.id}/archive/videos`, { quiet: true }).then((answer) => takeVideos(videos, answer), () => takeVideos(videos, { count: 0 }));
}

/**
 * Ask the server to import the archive.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the path is empty or refused.
 */
async function startImport(s) {
  const path = s.field.input.value.trim();
  if (isBlankPath(path)) {
    showFieldError(s.field, t("ui.archive.file.empty"));
    return false;
  }
  showFieldError(s.field, "");
  try {
    const job = await api("/api/archives/import", { method: "POST", body: { path }, quiet: true });
    writeSetting(ARCHIVE_FILE_KEY, path);
    window.setTimeout(() => s.onStarted(job), 0);
    return undefined;
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    showFieldError(s.field, errorText(failure));
    return false;
  }
}

/**
 * Open the "Import a project" dialog.
 * @param {Function} onStarted - called with the queued job after the dialog closed.
 */
export function openArchiveImportDialog(onStarted) {
  const field = pathField({ id: "archive-file", mode: "zip", texts: FILE_TEXTS, value: readSetting(ARCHIVE_FILE_KEY, "") });
  const s = { field, onStarted };
  const body = el("div", { class: "form" }, el("p", { text: t("ui.archive.import.intro") }), field.element);
  openDialog({ title: t("ui.archive.import.title"), body, initialFocus: "#archive-file", actions: [{ label: t("ui.archive.import.start"), kind: "primary", onClick: () => startImport(s) }] });
}
