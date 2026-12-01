/**
 * The "Export" dialog: where to write (a folder of this computer, new or empty), what to export (all images,
 * only the labelled ones, or the selection of the grid) and in which layout (class folders, or one folder of
 * images with a CSV), with the masks as an option. The server refuses a folder that has anything in it, so
 * nothing is ever overwritten; that refusal is written under the field and the dialog stays open. An empty path is
 * written under the field as the person leaves it, and the button that starts the export stays disabled until
 * something is typed (no request for it).
 * @module components/export-dialog
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { isBlankPath } from "../shell/field-rules.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { BOX_TYPES, CLASSIFICATION, typePath } from "../shell/types.js";

const FOLDER_KEY = "export_folder";
const LAYOUT_KEY = "export_layout";
const MASKS_KEY = "export_masks";
const SCOPE_TEXT = { all: "ui.export.scope.all", labeled: "ui.export.scope.labeled", selected: "ui.export.scope.selected" };
const LAYOUT_TEXT = { folders: "ui.export.layout.folders", csv: "ui.export.layout.csv" };
const LAYOUT_HELP = { folders: "ui.export.layout.folders_help", csv: "ui.export.layout.csv_help" };
/** The formats of an export of boxes, in the order of the buttons; the first is the default. */
export const BOX_FORMATS = ["coco", "yolo", "cvat"];
const FORMAT_KEY = "export_format";
const FORMAT_TEXT = { coco: "ui.export.format.coco", yolo: "ui.export.format.yolo", cvat: "ui.export.format.cvat" };
const FORMAT_HELP = { coco: "ui.export.format.coco_help", yolo: "ui.export.format.yolo_help", cvat: "ui.export.format.cvat_help" };

/**
 * Build the body of an export request.
 * @param {Object} form - what the person chose.
 * @param {string} form.folder - the folder.
 * @param {string} form.scope - `all`, `labeled` or `selected`.
 * @param {string} form.layout - `folders` or `csv`.
 * @param {boolean} form.masks - copy the masks too.
 * @param {string[]} form.ids - the selected image ids.
 * @param {boolean} [form.confirmed] - the person was warned about a system folder and went on.
 * @param {string} [form.type] - the annotation type whose labels are exported.
 * @param {number|null} [form.task] - the id of the task to export (all of the project when null).
 * @param {string|null} [form.format] - `coco`, `yolo` or `cvat` for a type of boxes (then `layout` and `masks` do not apply).
 * @returns {Object} the body for `POST /api/projects/{id}/export`.
 */
export function exportBody({ folder, scope, layout, masks, ids, confirmed = false, type = CLASSIFICATION, task = null, format = null }) {
  const body = { folder, scope, layout, masks, confirmed, type };
  if (format !== null) {
    body.format = format;
  }
  if (task !== null) {
    body.task = task;
  }
  if (scope === "selected") {
    body.ids = ids;
  }
  return body;
}

/**
 * Open the dialog.
 * @param {Object} options - what to show.
 * @param {{id: string, name: string, type: string}} options.project - the project to export and the annotation type worked on.
 * @param {{id: number, name: string, images: number, labeled: number}|null} [options.task] - export only this task.
 * @param {string} [options.layout] - the layout to start with (default: the last one used); for a type of boxes, the format.
 * @param {string[]} [options.selected] - ids of the images selected in the grid (the third scope needs some).
 * @param {Function} options.onStarted - called with the queued job after the dialog closed.
 */
export async function openExportDialog({ project, layout, selected = [], task = null, onStarted }) {
  let counts = null;
  try {
    counts = task ? { total_images: task.images, labeled: task.labeled } : await api(`${typePath(project.id, project.type)}/labels/summary`, { quiet: true });
  } catch (error) {
    /* the options show without counts */
  }
  const scopes = [
    ["all", counts ? counts.total_images : null],
    ["labeled", counts ? counts.labeled : null],
    ["selected", selected.length],
  ];
  const boxes = BOX_TYPES.has(project.type);
  const remembered = boxes ? readSetting(FORMAT_KEY, BOX_FORMATS[0]) : readSetting(LAYOUT_KEY, "folders");
  const chosen = { scope: selected.length > 0 ? "selected" : "all", layout: layout ?? remembered };
  if (boxes && !BOX_FORMATS.includes(chosen.layout)) {
    chosen.layout = BOX_FORMATS[0];
  }
  const layoutText = boxes ? FORMAT_TEXT : LAYOUT_TEXT;
  const layoutHelpText = boxes ? FORMAT_HELP : LAYOUT_HELP;
  const radios = (name, items, current, onChange) =>
    items.map(([value, text, hint, disabled]) => {
      const input = el("input", { type: "radio", name, id: `export-${name}-${value}`, value, disabled });
      input.checked = value === current;
      input.addEventListener("change", () => onChange(value));
      return el("label", { class: "check", for: input.id }, input, el("span", {}, text, hint ? el("span", { class: "muted export-hint", text: hint }) : null));
    });
  const folder = el("input", { class: "input", id: "export-folder", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", value: readSetting(FOLDER_KEY, ""), placeholder: t("ui.export.folder.placeholder"), "aria-describedby": "export-folder-help export-folder-error" });
  const error = el("p", { class: "field-error", id: "export-folder-error", role: "alert" });
  const masks = el("input", { type: "checkbox", id: "export-masks" });
  masks.checked = readSetting(MASKS_KEY, "off") === "on";
  const layoutHelp = el("p", { class: "muted" });
  const paintLayout = () => {
    layoutHelp.textContent = t(layoutHelpText[chosen.layout]);
  };
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: task ? t(boxes ? "ui.export.intro_task_boxes" : "ui.export.intro_task", { name: task.name }) : t(boxes ? "ui.export.intro_boxes" : "ui.export.intro", { name: project.name }) }),
    el("div", { class: "field" }, el("label", { class: "field-label", for: "export-folder", text: t("ui.export.folder.label") }), folder, error),
    el("p", { class: "muted", id: "export-folder-help", text: t("ui.export.folder.help") }),
    el(
      "fieldset",
      { class: "labeled-conflicts" },
      el("legend", { class: "field-label", text: t("ui.export.scope.title") }),
      ...radios(
        "scope",
        scopes.map(([value, count]) => [value, t(SCOPE_TEXT[value]), count === null ? "" : t("ui.export.images", { count, shown: formatNumber(count) }), value === "selected" && selected.length === 0]),
        chosen.scope,
        (value) => {
          chosen.scope = value;
        },
      ),
    ),
    el(
      "fieldset",
      { class: "labeled-conflicts" },
      el("legend", { class: "field-label", text: t(boxes ? "ui.export.format.title" : "ui.export.layout.title") }),
      ...radios(
        "layout",
        Object.keys(layoutText).map((value) => [value, t(layoutText[value])]),
        chosen.layout,
        (value) => {
          chosen.layout = value;
          paintLayout();
        },
      ),
      layoutHelp,
    ),
    el("label", { class: "check", for: "export-masks", hidden: boxes }, masks, el("span", { text: t("ui.export.masks") })),
    el("p", { class: "muted", text: t(boxes ? "ui.export.never_boxes" : "ui.export.never") }),
  );
  paintLayout();

  const warning = createFolderWarning();
  let touched = false;

  /**
   * Ask the server to export.
   * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the server refused.
   */
  async function start() {
    error.textContent = "";
    folder.removeAttribute("aria-invalid");
    const typed = folder.value.trim();
    if (isBlankPath(typed)) {
      touched = true;
      check();
      folder.focus();
      return false;
    }
    try {
      const job = await api(`/api/projects/${project.id}/export`, {
        method: "POST",
        body: exportBody({ folder: typed, scope: chosen.scope, layout: boxes ? "folders" : chosen.layout, masks: boxes ? false : masks.checked, ids: selected, confirmed: warning.confirmed(typed), type: project.type, task: task?.id ?? null, format: boxes ? chosen.layout : null }),
        quiet: true,
      });
      writeSetting(FOLDER_KEY, typed);
      writeSetting(boxes ? FORMAT_KEY : LAYOUT_KEY, chosen.layout);
      if (!boxes) {
        writeSetting(MASKS_KEY, masks.checked ? "on" : "off");
      }
      window.setTimeout(() => onStarted(job), 0);
      return undefined;
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      error.textContent = errorText(failure);
      warning.note(failure, typed);
      folder.setAttribute("aria-invalid", "true");
      folder.focus();
      return false;
    }
  }

  folder.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      document.querySelector("dialog[open] .dialog-foot .btn-primary")?.click();
    }
  });
  const dialog = openDialog({ title: task ? t("ui.export.title_task") : t("ui.export.title"), body, initialFocus: "#export-folder", actions: [{ label: t("ui.export.start"), kind: "primary", onClick: start }] });

  /**
   * Show the empty-path message (once the field was touched) and disable the start button while the path is empty.
   */
  function check() {
    const blank = isBlankPath(folder.value);
    error.textContent = blank && touched ? t("ui.export.folder.empty") : "";
    if (blank && touched) {
      folder.setAttribute("aria-invalid", "true");
    } else {
      folder.removeAttribute("aria-invalid");
    }
    dialog.element.querySelector(".dialog-foot .btn-primary").disabled = blank;
  }
  folder.addEventListener("input", () => {
    touched = true;
    check();
  });
  folder.addEventListener("blur", () => {
    touched = true;
    check();
  });
  check();
}
