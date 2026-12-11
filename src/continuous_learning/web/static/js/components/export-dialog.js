/**
 * The "Export" dialog: where to write (a folder, new or empty), what to export (all images,
 * only the labelled ones, or the selection of the grid) and in which layout (class folders, or one folder of
 * images with a CSV), with the masks as an option. For boxes, polygons and masks the format is the one chosen in
 * the Export menu: it is the title of the dialog ("Export as COCO") and only a link ("Choose another format")
 * shows the formats again; one quiet line says what is written and the rest is under "What is written". Polygons and
 * masks also choose the output: separate objects or the class of each pixel, and only the formats that write it
 * are offered (the per-class masks choose the class of each pixel). The server refuses a
 * folder that has anything in it, so nothing is ever overwritten; that refusal is written under the field (with
 * the names of the folders, the whole path is the tooltip) and the dialog stays open. The button that starts the
 * export is always enabled: an empty path is answered under the field, with no request.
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
import { BOX_TYPES, CLASSIFICATION, SHAPE_TYPES, offersMasks, typePath } from "../shell/types.js";

const FOLDER_KEY = "export_folder";
const LAYOUT_KEY = "export_layout";
const MASKS_KEY = "export_masks";
const SCOPE_TEXT = { all: "ui.export.scope.all", labeled: "ui.export.scope.labeled", selected: "ui.export.scope.selected" };
const LAYOUT_TEXT = { folders: "ui.export.layout.folders", csv: "ui.export.layout.csv" };
const LAYOUT_HELP = { folders: "ui.export.layout.folders_help", csv: "ui.export.layout.csv_help" };
/** The formats of an export of boxes, in the order of the buttons; the first is the default. */
const BOX_FORMATS = ["coco", "yolo", "cvat"];
/** The formats of an export of polygons and masks, in the order of the buttons; the first is the default. */
export const SHAPE_FORMATS = ["coco", "yolo", "cvat", "masks", "mask_classes"];
const FORMAT_KEY = "export_format";
const OUTPUT_KEY = "export_output";
/** The outputs of an export of polygons and masks and the formats that write each; the first is the default. */
export const OUTPUT_FORMATS = { instance: ["coco", "yolo", "cvat", "masks"], semantic: ["masks", "mask_classes"] };
const OUTPUT_TEXT = { instance: "ui.export.output.instance", semantic: "ui.export.output.semantic" };
const OUTPUT_HINT = { instance: "ui.export.output.instance_hint", semantic: "ui.export.output.semantic_hint" };
const FORMAT_HELP = {
  boxes: { coco: "ui.export.format.coco_help", yolo: "ui.export.format.yolo_help", cvat: "ui.export.format.cvat_help" },
  shapes: {
    coco: "ui.export.format.coco_help_shapes",
    yolo: "ui.export.format.yolo_help_shapes",
    cvat: "ui.export.format.cvat_help_shapes",
    masks: "ui.export.format.masks_help",
    mask_classes: "ui.export.format.mask_classes_help",
  },
};
const FORMAT_LINE = {
  boxes: { coco: "ui.export.format.coco_line", yolo: "ui.export.format.yolo_line", cvat: "ui.export.format.cvat_line" },
  shapes: {
    coco: "ui.export.format.coco_line_shapes",
    yolo: "ui.export.format.yolo_line_shapes",
    cvat: "ui.export.format.cvat_line_shapes",
    masks: "ui.export.format.masks_line",
    mask_classes: "ui.export.format.mask_classes_line",
  },
};
const FORMAT_TITLE = {
  coco: "ui.export.title.coco",
  yolo: "ui.export.title.yolo",
  cvat: "ui.export.title.cvat",
  masks: "ui.export.title.masks",
  mask_classes: "ui.export.title.mask_classes",
};
const FORMAT_SHORT = {
  coco: "ui.export.card.format.coco",
  yolo: "ui.export.card.format.yolo",
  cvat: "ui.export.card.format.cvat",
  masks: "ui.export.card.format.masks",
  mask_classes: "ui.export.card.format.mask_classes",
};
const INTRO = { boxes: "ui.export.intro_boxes", shapes: "ui.export.intro_shapes" };
const INTRO_TASK = { boxes: "ui.export.intro_task_boxes", shapes: "ui.export.intro_task_shapes" };
const NEVER = { boxes: "ui.export.never_boxes", shapes: "ui.export.never_shapes" };

/**
 * Build the body of an export request.
 * @param {Object} form - what the person chose.
 * @param {string} form.folder - the folder.
 * @param {string} form.scope - `all`, `labeled` or `selected`.
 * @param {string} form.layout - `folders` or `csv`.
 * @param {boolean} form.masks - copy the masks too.
 * @param {boolean} [form.reference] - also export the boxes an import kept to measure (a type of boxes).
 * @param {string[]} form.ids - the selected image ids.
 * @param {boolean} [form.confirmed] - the person was warned about a system folder and went on.
 * @param {string} [form.type] - the annotation type whose labels are exported.
 * @param {number|null} [form.task] - the id of the task to export (all of the project when null).
 * @param {string|null} [form.format] - `coco`, `yolo` or `cvat` for a type of boxes, and also `masks` or `mask_classes` for polygons and masks (then `layout` and `masks` do not apply).
 * @param {string|null} [form.output] - for polygons and masks, `instance` (separate objects) or `semantic` (the class of each pixel).
 * @returns {Object} the body for `POST /api/projects/{id}/export`.
 */
function exportBody({ folder, scope, layout, masks, ids, confirmed = false, type = CLASSIFICATION, task = null, format = null, output = null, reference = false }) {
  const body = { folder, scope, layout, masks, confirmed, type };
  if (reference) {
    body.reference = true;
  }
  if (format !== null) {
    body.format = format;
  }
  if (output !== null) {
    body.output = output;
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
 * Give the output an export of polygons and masks starts with.
 * @param {string} format - the format chosen in the Export menu.
 * @param {string} remembered - the output used last.
 * @returns {string} `semantic` for the per-class masks, the remembered one for mask PNG, else `instance`.
 */
export function startOutput(format, remembered) {
  if (!OUTPUT_FORMATS.instance.includes(format)) {
    return "semantic";
  }
  if (!OUTPUT_FORMATS.semantic.includes(format)) {
    return "instance";
  }
  return remembered in OUTPUT_FORMATS ? remembered : "instance";
}

/**
 * Write the line that tells how many labeled images are in each state.
 * @param {{status: {in_progress: number, complete: number, no_object: number}}} summary - the label summary.
 * @returns {string} the sentence.
 */
function statesText(summary) {
  return t("ui.export.states", { progress: formatNumber(summary.status.in_progress), complete: formatNumber(summary.status.complete), none: formatNumber(summary.status.no_object) });
}

/**
 * Open the dialog.
 * @param {Object} options - what to show.
 * @param {{id: string, name: string, type: string}} options.project - the project to export and the annotation type worked on.
 * @param {{id: number, name: string, images: number, labeled: number}|null} [options.task] - export only this task.
 * @param {string} [options.layout] - the layout to start with (default: the last one used); for boxes, polygons and masks, the format.
 * @param {string[]} [options.selected] - ids of the images selected in the grid (the third scope needs some).
 * @param {Function} options.onStarted - called with the queued job after the dialog closed.
 */
export function openExportDialog({ project, layout, selected = [], task = null, onStarted }) {
  const counts = task ? { total_images: task.images, labeled: task.labeled } : null;  // a project: read after the dialog is open
  const scopes = [
    ["all", counts ? counts.total_images : null],
    ["labeled", counts ? counts.labeled : null],
    ["selected", selected.length],
  ];
  const shapes = SHAPE_TYPES.has(project.type);
  const boxes = BOX_TYPES.has(project.type) || shapes;  // an export in a format of annotation files
  const kind = shapes ? "shapes" : "boxes";
  const formats = shapes ? SHAPE_FORMATS : BOX_FORMATS;
  const remembered = boxes ? readSetting(FORMAT_KEY, formats[0]) : readSetting(LAYOUT_KEY, "folders");
  const chosen = { scope: selected.length > 0 ? "selected" : "all", layout: layout ?? remembered };
  if (boxes && !formats.includes(chosen.layout)) {
    chosen.layout = formats[0];
  }
  chosen.output = shapes ? startOutput(chosen.layout, readSetting(OUTPUT_KEY, "instance")) : null;
  const layoutText = LAYOUT_TEXT;
  const layoutHelpText = boxes ? FORMAT_HELP[kind] : LAYOUT_HELP;
  const radios = (name, items, current, onChange) =>
    items.map(([value, text, hint, disabled]) => {
      const input = el("input", { type: "radio", name, id: `export-${name}-${value}`, value, disabled });
      input.checked = value === current;
      input.addEventListener("change", () => onChange(value));
      return el("label", { class: "check", for: input.id }, input, el("span", {}, text, hint !== undefined && hint !== null ? el("span", { class: "muted export-hint", text: hint }) : null));
    });
  const folder = el("input", { class: "input", id: "export-folder", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", value: readSetting(FOLDER_KEY, ""), placeholder: t("ui.export.folder.placeholder"), "aria-describedby": "export-folder-help export-folder-error" });
  const error = el("p", { class: "field-error", id: "export-folder-error", role: "alert" });
  const masks = el("input", { type: "checkbox", id: "export-masks" });
  masks.checked = readSetting(MASKS_KEY, "off") === "on";
  const reference = el("input", { type: "checkbox", id: "export-reference" });
  const layoutHelp = el("p", { class: "muted" });
  const layoutDetail = el("p", { class: "muted" });
  const switcher = el("div", { class: "segmented", role: "group", "aria-label": t("ui.export.format.title"), hidden: true });
  const otherFormat = el("button", { type: "button", class: "btn btn-secondary btn-sm export-other", text: t("ui.export.format.other"), onclick: () => {
    switcher.hidden = false;
    otherFormat.hidden = true;
    switcher.querySelector("button").focus();
  } });
  const paintLayout = () => {
    layoutHelp.textContent = t(boxes ? FORMAT_LINE[kind][chosen.layout] : layoutHelpText[chosen.layout]);
    layoutDetail.textContent = boxes ? t(layoutHelpText[chosen.layout]) : "";
    for (const button of switcher.children) {
      button.setAttribute("aria-pressed", String(button.dataset.format === chosen.layout));
      button.hidden = shapes && !OUTPUT_FORMATS[chosen.output].includes(button.dataset.format);
    }
    const heading = document.querySelector("dialog[open] .dialog-title");
    if (boxes && heading) {
      heading.textContent = t(FORMAT_TITLE[chosen.layout]);
    }
  };
  switcher.append(...formats.map((value) => el("button", { type: "button", "data-format": value, text: t(FORMAT_SHORT[value]), onclick: () => {
    chosen.layout = value;
    paintLayout();
  } })));
  const outputBlock = shapes
    ? el(
        "fieldset",
        { class: "labeled-conflicts export-output" },
        el("legend", { class: "field-label", text: t("ui.export.output.title") }),
        ...radios(
          "output",
          Object.keys(OUTPUT_FORMATS).map((value) => [value, t(OUTPUT_TEXT[value]), t(OUTPUT_HINT[value])]),
          chosen.output,
          (value) => {
            chosen.output = value;
            if (!OUTPUT_FORMATS[value].includes(chosen.layout)) {
              chosen.layout = OUTPUT_FORMATS[value][0];
            }
            paintLayout();
          },
        ),
      )
    : null;
  const layoutBlock = boxes
    ? el(
        "div",
        { class: "form" },
        outputBlock,
        layoutHelp,
        otherFormat,
        switcher,
        el("details", { class: "export-written" }, el("summary", { text: t("ui.export.written") }), layoutDetail, el("p", { class: "muted", text: t(NEVER[kind]) })),
      )
    : el(
        "fieldset",
        { class: "labeled-conflicts" },
        el("legend", { class: "field-label", text: t("ui.export.layout.title") }),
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
      );
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: task ? t(boxes ? INTRO_TASK[kind] : "ui.export.intro_task", { name: task.name }) : t(boxes ? INTRO[kind] : "ui.export.intro", { name: project.name }) }),
    el("div", { class: "field" }, el("label", { class: "field-label", for: "export-folder", text: t("ui.export.folder.label") }), folder, error),
    el("p", { class: "muted", id: "export-folder-help", text: t("ui.export.folder.help") }),
    el(
      "fieldset",
      { class: "labeled-conflicts" },
      el("legend", { class: "field-label", text: t("ui.export.scope.title") }),
      ...radios(
        "scope",
        scopes.map(([value, count]) => [value, t(SCOPE_TEXT[value]), value === "selected" && count === 0 ? t("ui.export.selected_none") : count === null ? "" : t("ui.export.images", { count, shown: formatNumber(count) }), value === "selected" && selected.length === 0]),
        chosen.scope,
        (value) => {
          chosen.scope = value;
        },
      ),
      boxes ? el("p", { class: "muted export-states", hidden: !counts?.status, text: counts?.status ? statesText(counts) : "" }) : null,
    ),
    layoutBlock,
    boxes && !shapes ? el("label", { class: "check", for: "export-reference" }, reference, el("span", { text: t("ui.export.reference") })) : null,
    el("label", { class: "check", for: "export-masks", hidden: boxes || !offersMasks(project) }, masks, el("span", { text: t("ui.export.masks") })),
    boxes ? null : el("p", { class: "muted", text: t("ui.export.never_plain") }),
    boxes ? null : el("details", { class: "export-written" }, el("summary", { text: t("ui.export.written") }), el("p", { class: "muted", text: t("ui.export.never") })),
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
    error.removeAttribute("title");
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
        body: exportBody({ folder: typed, scope: chosen.scope, layout: boxes ? "folders" : chosen.layout, masks: !boxes && offersMasks(project) && masks.checked, ids: selected, confirmed: warning.confirmed(typed), type: project.type, task: task?.id ?? null, format: boxes ? chosen.layout : null, output: chosen.output, reference: !shapes && reference.checked }),
        quiet: true,
      });
      writeSetting(FOLDER_KEY, typed);
      writeSetting(boxes ? FORMAT_KEY : LAYOUT_KEY, chosen.layout);
      if (shapes) {
        writeSetting(OUTPUT_KEY, chosen.output);
      }
      if (!boxes && offersMasks(project)) {
        writeSetting(MASKS_KEY, masks.checked ? "on" : "off");
      }
      window.setTimeout(() => onStarted(job), 0);
      return undefined;
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      error.textContent = errorText(failure);
      error.title = errorText(failure);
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
  const dialog = openDialog({ title: boxes ? t(FORMAT_TITLE[chosen.layout]) : task ? t("ui.export.title_task") : t("ui.export.title"), body, initialFocus: "#export-folder", actions: [{ label: t("ui.export.start"), kind: "primary", onClick: start }] });

  if (!task) {
    // the dialog opens at once; the counts of the options arrive a moment later
    api(`${typePath(project.id, project.type)}/labels/summary`, { quiet: true }).then((summary) => {
      for (const [value, count] of [["all", summary.total_images], ["labeled", summary.labeled]]) {
        const hint = dialog.element.querySelector(`label[for="export-scope-${value}"] .export-hint`);
        if (hint) {
          hint.textContent = t("ui.export.images", { count, shown: formatNumber(count) });
        }
      }
      const states = dialog.element.querySelector(".export-states");
      if (states && summary.status) {
        states.textContent = statesText(summary);
        states.hidden = false;
      }
    }, () => undefined);  // without the counts the options stay as they are
  }

  /**
   * Show the empty-path message once the field was touched; the start button stays enabled.
   */
  function check() {
    const blank = isBlankPath(folder.value);
    error.textContent = blank && touched ? t("ui.export.folder.empty") : "";
    if (blank && touched) {
      folder.setAttribute("aria-invalid", "true");
    } else {
      folder.removeAttribute("aria-invalid");
    }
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
