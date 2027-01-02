/**
 * The first dialog of the import of boxes, polygons and masks: the format, the file or folder and the folder of the images, and the preview request that opens the second dialog.
 * @module components/boxes/boxes-dialog-source
 */

import { ApiError, errorText } from "../../shell/api.js";
import { confirmOnEnter, openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { createFolderWarning } from "../../shell/folder-warning.js";
import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { FOLDER_FORMATS, KINDS, TRACKS, readFirstPreview, textOf } from "./boxes-dialog-parts.js";
import { createPathPicker } from "../path-picker.js";
import { openPreview } from "./boxes-dialog-preview.js";
import { openTracksPreview, requestTracksPreview } from "./boxes-dialog-tracks.js";

/** What the Browse button picks for each format: a folder, a file with the extension of the format, or either (tracks). */
const PICK_MODE = { coco: "json", cvat: "xml", yolo: "folder", masks: "folder", voc: "folder", labelme: "folder", tracks: "either" };

/**
 * Make the state of the first dialog: what it was given, the settings it shows and the widgets of the form.
 * @param {string} kind - "boxes" or "shapes".
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project.
 * @param {Function} onStarted - called with the queued job after the dialogs closed.
 * @param {Object|null} previous - the settings to show again (when coming back from the preview).
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 * @param {Function|null} onTracks - called with the result after the tracks of a video were imported.
 * @returns {Object} the state.
 */
function createSourceState(kind, project, onStarted, previous, tasks, onTracks) {
  const kindFormats = kind === "boxes" ? [...KINDS.boxes.formats, TRACKS] : KINDS[kind].formats;  // only boxes have tracks
  const stored = readSetting(`${kind}_format`, "coco");
  const state = previous ?? { kind, type: project.type, format: kindFormats.includes(stored) ? stored : "coco", path: "", imagesFolder: "", stripPrefix: false, polygonsAsBoxes: false };
  const text = textOf(kind);
  const formats = kindFormats.map((format) => {
    const input = el("input", { type: "radio", name: "boxes-format", id: `boxes-format-${format}`, value: format, "aria-label": text(`format.${format}`) });
    input.checked = state.format === format;
    return { format, input, label: el("label", { class: "check", for: input.id }, input, el("span", { text: text(`format.${format}`) })) };
  });
  const images = el("input", { class: "input", id: "boxes-images", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", "aria-describedby": "boxes-images-help" });
  const imagesPicker = createPathPicker({ input: images, id: "boxes-images-picker", types: ["images"] });
  const imagesField = el(
    "div",
    { class: "field" },
    el("label", { class: "field-label", for: "boxes-images", text: text("images_folder") }),
    imagesPicker.row,
    el("p", { class: "muted", id: "boxes-images-help", text: text("images_folder_help") }),
  );
  const path = el("input", { class: "input", id: "boxes-path", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", "aria-describedby": "boxes-help boxes-error" });
  const picker = createPathPicker({ input: path, id: "boxes-picker" });
  return {
    kind,
    project,
    onStarted,
    onTracks,
    tasks,
    state,
    text,
    formatKey: `${kind}_format`,
    imagesKey: `${kind}_images_folder:${project.id}`,  // the folders are remembered per project
    warning: createFolderWarning(),
    formats,
    path,
    picker,
    label: el("label", { class: "field-label", for: "boxes-path" }),
    help: el("p", { class: "muted", id: "boxes-help" }),
    error: el("p", { class: "field-error", id: "boxes-error", role: "alert" }),
    images,
    imagesField,
    status: el("p", { class: "muted", role: "status" }),
  };
}

/**
 * Name the setting that remembers the path typed for a format in this project.
 * @param {Object} s - the state of the dialog (`createSourceState`).
 * @param {string} format - the format.
 * @returns {string} the key, for example `boxes_coco:p0001`.
 */
function pathKey(s, format) {
  return `${s.kind}_${format}:${s.project.id}`;
}

/**
 * Take the format a radio button chose: the path typed for the old one is kept, the new one starts with the last one kept for it or else with the path just
 * typed, and the texts of the new one show.
 * @param {Object} s - the state of the dialog (`createSourceState`).
 * @param {{format: string}} item - the radio button chosen.
 */
function changeFormat(s, item) {
  const typed = s.path.value.trim();
  writeSetting(pathKey(s, s.state.format), typed);
  s.state.format = item.format;
  s.state.polygonsAsBoxes = false;  // only a YOLO folder has the option
  paintFormat(s);
  if (s.path.value === "") {
    s.path.value = typed;  // nothing was kept for the new format: the path just typed stays, it is often the same source
  }
}

/**
 * Open the first dialog: the format and its path.
 * @param {string} kind - "boxes" or "shapes".
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project.
 * @param {Function} onStarted - called with the queued job after the dialogs closed.
 * @param {Object|null} previous - the settings to show again (when coming back from the preview).
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 * @param {Function|null} [onTracks=null] - called with the result after the tracks of a video were imported.
 */
export function openSource(kind, project, onStarted, previous, tasks, onTracks = null) {
  const s = createSourceState(kind, project, onStarted, previous, tasks, onTracks);
  for (const item of s.formats) {
    item.input.addEventListener("change", () => changeFormat(s, item));
  }
  s.images.value = s.state.imagesFolder || (readSetting(s.imagesKey, "") ?? "");
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: s.text("intro") }),
    el("div", { class: "field", role: "radiogroup", "aria-label": t("ui.boximport.format.label") }, ...s.formats.map((item) => item.label)),
    el("div", { class: "field" }, s.label, s.picker.row, s.error),
    s.help,
    s.imagesField,
    s.status,
  );
  paintFormat(s);
  for (const field of [s.path, s.images]) {
    field.addEventListener("keydown", confirmOnEnter);
  }
  const first = openDialog({ title: s.text("title"), body, initialFocus: "#boxes-path", actions: [{ label: t("ui.labeled.preview"), kind: "primary", onClick: () => preview(s) }] });
  first.element.classList.add("dialog-wide");  // as wide as the preview, so the dialog does not jump
}

/**
 * Show the texts of the format chosen.
 * @param {Object} s - the state of the dialog (`createSourceState`).
 */
function paintFormat(s) {
  s.label.textContent = s.text(`path.${s.state.format}`);
  s.path.setAttribute("placeholder", s.text(`placeholder.${s.state.format}`));
  s.path.value = readSetting(pathKey(s, s.state.format), "") ?? "";
  s.help.textContent = s.text(`source_help.${s.state.format}`);
  s.picker.setMode(PICK_MODE[s.state.format]);
  s.imagesField.hidden = FOLDER_FORMATS.has(s.state.format) || s.state.format === TRACKS;
  s.error.textContent = "";  // the message was about the path of the other format
  s.path.removeAttribute("aria-invalid");
}

/**
 * Read the preview and open the second dialog.
 * @param {Object} s - the state of the dialog (`createSourceState`).
 * @returns {Promise<boolean|undefined>} false (keeps this dialog open) when the server refused the source.
 */
async function preview(s) {
  s.error.textContent = "";
  s.path.removeAttribute("aria-invalid");
  const typed = s.path.value.trim();
  if (typed === "") {
    s.error.textContent = s.text(`empty.${s.state.format}`);
    s.path.setAttribute("aria-invalid", "true");
    s.path.focus();
    return false;
  }
  const next = { ...s.state, path: typed, imagesFolder: s.images.value.trim(), stripPrefix: false, confirmed: s.warning.confirmed(typed) };
  s.status.textContent = t("ui.labeled.reading");
  try {
    const read = next.format === TRACKS ? { state: next, data: await requestTracksPreview(s.project.id, next) } : await readFirstPreview(s.project.id, next);
    writeSetting(pathKey(s, next.format), typed);
    writeSetting(s.formatKey, next.format);
    writeSetting(s.imagesKey, next.imagesFolder);
    window.setTimeout(() => (next.format === TRACKS ? openTracksPreview(s.project, read.state, read.data, s.onStarted, s.tasks, s.onTracks) : openPreview(s.project, read.state, read.data, s.onStarted, s.tasks)), 0);
    return undefined;
  } catch (failure) {
    s.status.textContent = "";
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    s.error.textContent = errorText(failure);
    s.warning.note(failure, typed);
    s.path.setAttribute("aria-invalid", "true");
    s.path.focus();
    return false;
  }
}
