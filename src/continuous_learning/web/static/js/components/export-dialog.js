/**
 * The "Export" dialog: where to write (a folder, new or empty, typed or picked with Browse), what to export (all images,
 * only the labelled ones, or the selection of the grid) and in which layout (class folders, or one folder of
 * images with a CSV), with the masks as an option. For boxes, polygons and masks the format is the one chosen in
 * the Export menu: it is the title of the dialog ("Export as COCO") and only a link ("Choose another format")
 * shows the formats again; one quiet line says what is written and the rest is under "What is written". Polygons and
 * masks also choose the output: separate objects or the class of each pixel; the output the format cannot write is
 * off, and "Choose another format" shows only the formats that write the output chosen. The server refuses a
 * folder that has anything in it, so nothing is ever overwritten; that refusal is written under the field (with
 * the names of the folders, the whole path is the tooltip) and the dialog stays open; a refusal that is not about the
 * folder (nothing to export, for example) is written at the foot of the dialog. The button that starts the
 * export is always enabled: an empty path is answered under the field, with no request. When a project of boxes has
 * videos, the formats MOT and CVAT for video 1.1 are offered too: they write the frames of one video, chosen in a
 * list, so the scope and the images kept to measure are not shown for them.
 * @module components/export-dialog
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { confirmOnEnter, openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { isBlankPath } from "../shell/field-rules.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { BOX_TYPES, CLASSIFICATION, SHAPE_TYPES, offersMasks, typePath } from "../shell/types.js";
import { createPathPicker, exportFolderExample } from "./path-picker.js";
import { aboutTheFolder, exportFolderKey } from "./training-set-form.js";

const LAYOUT_KEY = "export_layout";
const MASKS_KEY = "export_masks";
const SCOPE_TEXT = { all: "ui.export.scope.all", labeled: "ui.export.scope.labeled", selected: "ui.export.scope.selected" };
/** The layouts of an export of classes, in the order of the buttons; the first is the default. */
const LAYOUTS = ["folders", "csv"];
const LAYOUT_HELP = { folders: "ui.export.layout.folders_help", csv: "ui.export.layout.csv_help" };
/** The formats of an export of boxes, in the order of the buttons; the first is the default. */
const BOX_FORMATS = ["coco", "yolo", "cvat", "voc", "labelme"];
/** The formats of an export of polygons and masks, in the order of the buttons; the first is the default. */
export const SHAPE_FORMATS = ["coco", "yolo", "cvat", "labelme", "masks", "mask_classes"];
/** The formats that write the frames of one video with the tracks of its boxes (boxes only, when the project has a video). */
export const TRACK_FORMATS = ["mot", "cvat_video"];
const FORMAT_KEY = "export_format";
const OUTPUT_KEY = "export_output";
/** The formats that write a mask as an outline (simplified unless the person asks for every pixel edge). */
const OUTLINE_FORMATS = ["yolo", "labelme"];
/** The outputs of an export of polygons and masks and the formats that write each; the first is the default. */
export const OUTPUT_FORMATS = { instance: ["coco", "yolo", "cvat", "labelme", "masks"], semantic: ["masks", "mask_classes"] };
const OUTPUT_TEXT = { instance: "ui.export.output.instance", semantic: "ui.export.output.semantic" };
const OUTPUT_HINT = { instance: "ui.export.output.instance_hint", semantic: "ui.export.output.semantic_hint" };
const FORMAT_HELP = {
  boxes: { coco: "ui.export.format.coco_help", yolo: "ui.export.format.yolo_help", cvat: "ui.export.format.cvat_help", voc: "ui.export.format.voc_help", labelme: "ui.export.format.labelme_help", mot: "ui.export.format.mot_help", cvat_video: "ui.export.format.cvat_video_help" },
  shapes: {
    coco: "ui.export.format.coco_help_shapes",
    yolo: "ui.export.format.yolo_help_shapes",
    cvat: "ui.export.format.cvat_help_shapes",
    labelme: "ui.export.format.labelme_help_shapes",
    masks: "ui.export.format.masks_help",
    mask_classes: "ui.export.format.mask_classes_help",
  },
};
const FORMAT_LINE = {
  boxes: { coco: "ui.export.format.coco_line", yolo: "ui.export.format.yolo_line", cvat: "ui.export.format.cvat_line", voc: "ui.export.format.voc_line", labelme: "ui.export.format.labelme_line", mot: "ui.export.format.mot_line", cvat_video: "ui.export.format.cvat_video_line" },
  shapes: {
    coco: "ui.export.format.coco_line_shapes",
    yolo: "ui.export.format.yolo_line_shapes",
    cvat: "ui.export.format.cvat_line_shapes",
    labelme: "ui.export.format.labelme_line_shapes",
    masks: "ui.export.format.masks_line",
    mask_classes: "ui.export.format.mask_classes_line",
  },
};
const FORMAT_TITLE = {
  folders: "ui.export.title.folders",
  csv: "ui.export.title.csv",
  coco: "ui.export.title.coco",
  yolo: "ui.export.title.yolo",
  cvat: "ui.export.title.cvat",
  voc: "ui.export.title.voc",
  labelme: "ui.export.title.labelme",
  mot: "ui.export.title.mot",
  cvat_video: "ui.export.title.cvat_video",
  masks: "ui.export.title.masks",
  mask_classes: "ui.export.title.mask_classes",
};
const FORMAT_SHORT = {
  folders: "ui.export.layout.folders",
  csv: "ui.export.layout.csv",
  coco: "ui.export.card.format.coco",
  yolo: "ui.export.card.format.yolo",
  cvat: "ui.export.card.format.cvat",
  voc: "ui.export.card.format.voc",
  labelme: "ui.export.card.format.labelme",
  mot: "ui.export.card.format.mot",
  cvat_video: "ui.export.card.format.cvat_video",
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
 * @param {string|null} form.layout - for classes, `folders` or `csv` (null for boxes, polygons and masks).
 * @param {boolean} form.masks - copy the masks too.
 * @param {boolean} [form.reference] - also export what an import kept to measure: the boxes of a type of boxes,
 *   or the images kept to measure of a type of classes (under reference/ in class folders).
 * @param {string[]} form.ids - the selected image ids.
 * @param {boolean} [form.confirmed] - the person was warned about a system folder and went on.
 * @param {string} [form.type] - the annotation type whose labels are exported.
 * @param {number|null} [form.task] - the id of the task to export (all of the project when null).
 * @param {string|null} [form.format] - `coco`, `yolo`, `cvat`, `voc` or `labelme` for a type of boxes (`labelme` also for polygons), and also `masks` or `mask_classes` for polygons and masks (then `masks` does not apply).
 * @param {string|null} [form.output] - for polygons and masks, `instance` (separate objects) or `semantic` (the class of each pixel).
 * @param {string|null} [form.video] - for `mot` and `cvat_video`, the id of the video whose frames are written.
 * @param {boolean} [form.exact] - for YOLO-seg and LabelMe, trace masks along every edge of their pixels.
 * @returns {Object} the body for `POST /api/projects/{id}/export`.
 */
function exportBody({ folder, scope, layout, masks, ids, confirmed = false, type = CLASSIFICATION, task = null, format = null, output = null, reference = false, exact = false, video = null }) {
  const body = { folder, scope, masks, confirmed, type };
  if (layout !== null) {
    body.layout = layout;
  }
  if (exact) {
    body.exact_outlines = true;
  }
  if (reference) {
    body.reference = true;
  }
  if (format !== null) {
    body.format = format;
  }
  if (output !== null) {
    body.output = output;
  }
  if (video !== null) {
    body.video = video;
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
  const { in_progress: progress, complete, no_object: none } = summary.status;
  return t(progress > 0 ? "ui.export.states" : "ui.export.states_done", { progress: formatNumber(progress), complete: formatNumber(complete), none: formatNumber(none) });
}

/**
 * Make a group of radio buttons.
 * @param {string} name - the name of the group (also in the ids).
 * @param {Array<Array>} items - `[value, text, hint, disabled]` for each button.
 * @param {string} current - the value checked.
 * @param {Function} onChange - called with the value chosen.
 * @returns {HTMLElement[]} the labels with their buttons.
 */
function radios(name, items, current, onChange) {
  return items.map(([value, text, hint, disabled]) => {
    const input = el("input", { type: "radio", name, id: `export-${name}-${value}`, value, disabled });
    input.checked = value === current;
    input.addEventListener("change", () => onChange(value));
    return el("label", { class: "check", for: input.id }, input, el("span", {}, text, hint !== undefined && hint !== null ? el("span", { class: "muted export-hint", text: hint }) : null));
  });
}

/**
 * Build the state of the dialog: the options, what is chosen and the fields.
 * @param {Object} options - what to show (see `openExportDialog`).
 * @returns {Object} the state.
 */
function createState(options) {
  const { project, layout } = options;
  const shapes = SHAPE_TYPES.has(project.type);
  const boxes = BOX_TYPES.has(project.type) || shapes;  // an export in a format of annotation files
  const kind = shapes ? "shapes" : "boxes";
  const formats = boxes ? (shapes ? SHAPE_FORMATS : BOX_FORMATS) : LAYOUTS;
  const tracks = BOX_TYPES.has(project.type);  // the formats of a video are offered once a video is found
  const remembered = boxes ? readSetting(FORMAT_KEY, formats[0]) : readSetting(LAYOUT_KEY, "folders");
  const s = { ...options, selected: options.selected ?? [], task: options.task ?? null, shapes, boxes, kind, formats, tracks, videos: [], touched: false, warning: createFolderWarning() };
  s.counts = s.task ? { total_images: s.task.images, labeled: s.task.labeled } : null;  // a project: read after the dialog is open
  s.chosen = { scope: s.selected.length > 0 ? "selected" : "all", layout: layout ?? remembered };
  if (!formats.includes(s.chosen.layout) && !(tracks && TRACK_FORMATS.includes(layout))) {  // a video's format: asked by its menu item
    s.chosen.layout = formats[0];
  }
  s.chosen.output = shapes ? startOutput(s.chosen.layout, readSetting(OUTPUT_KEY, "instance")) : null;
  s.layoutHelpText = boxes ? FORMAT_HELP[kind] : LAYOUT_HELP;
  s.folder = el("input", { class: "input", id: "export-folder", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", value: readSetting(exportFolderKey(project.id), ""), placeholder: exportFolderExample(), "aria-describedby": "export-folder-help export-folder-error" });
  s.picker = createPathPicker({ input: s.folder, id: "export-folder-picker", create: true, needsEmpty: true });
  s.error = el("p", { class: "field-error", id: "export-folder-error", role: "alert" });
  s.general = el("p", { class: "field-error", role: "alert" });
  s.masks = el("input", { type: "checkbox", id: "export-masks" });
  s.masks.checked = readSetting(MASKS_KEY, "off") === "on";
  s.reference = el("input", { type: "checkbox", id: "export-reference" });
  s.exact = el("input", { type: "checkbox", id: "export-exact" });
  s.exactLine = el("label", { class: "check", for: "export-exact", hidden: true }, s.exact, el("span", { text: t("ui.export.exact_outlines") }));
  s.layoutHelp = el("p", { class: "muted" });
  s.layoutDetail = el("p", { class: "muted" });
  s.switcher = el("div", { class: "segmented", role: "group", "aria-label": t("ui.export.format.title"), hidden: true });
  s.otherFormat = el("button", { type: "button", class: "btn btn-secondary btn-sm export-other", text: t("ui.export.format.other"), onclick: () => showFormats(s) });
  s.videoSelect = el("select", { class: "input", id: "export-video", "aria-describedby": "export-video-hint" });
  s.videoField = el("div", { class: "field", hidden: true }, el("label", { class: "field-label", for: "export-video", text: t("ui.export.video.label") }), s.videoSelect, el("p", { class: "muted", id: "export-video-hint", text: t("ui.export.video.hint") }));
  s.plain = el("div", { class: "form" });  // what the formats of a video leave out: the scope and the images kept to measure
  s.switcher.append(...(tracks ? [...formats, ...TRACK_FORMATS] : formats).map((value) => el("button", { type: "button", "data-format": value, text: t(FORMAT_SHORT[value]), onclick: () => chooseLayout(s, value) })));
  return s;
}

/**
 * Show the buttons of the formats ("Choose another format").
 * @param {Object} s - the state of the dialog.
 */
function showFormats(s) {
  s.switcher.hidden = false;
  s.otherFormat.hidden = true;
  s.switcher.querySelector("button").focus();
}

/**
 * Draw the line of the layout or format chosen, the buttons of the formats and the title.
 * @param {Object} s - the state of the dialog.
 */
function paintLayout(s) {
  const { chosen, boxes } = s;
  s.layoutHelp.textContent = t(boxes ? FORMAT_LINE[s.kind][chosen.layout] : s.layoutHelpText[chosen.layout]);  // classes: the line of the layout
  s.layoutDetail.textContent = boxes ? t(s.layoutHelpText[chosen.layout]) : "";
  for (const button of s.switcher.children) {
    button.setAttribute("aria-pressed", String(button.dataset.format === chosen.layout));
    button.hidden = (s.shapes && !OUTPUT_FORMATS[chosen.output].includes(button.dataset.format)) || (TRACK_FORMATS.includes(button.dataset.format) && s.videos.length === 0);
  }
  const track = TRACK_FORMATS.includes(chosen.layout);
  s.videoField.hidden = !track;
  s.plain.hidden = track;
  s.exactLine.hidden = !s.shapes || !OUTLINE_FORMATS.includes(chosen.layout);
  for (const value of Object.keys(OUTPUT_FORMATS)) {  // an output the format cannot write is off, with the reason
    const writes = !s.shapes || OUTPUT_FORMATS[value].includes(chosen.layout);
    const radio = s.outputBlock?.querySelector(`#export-output-${value}`);
    if (radio) {
      radio.disabled = !writes;
      s.outputBlock.querySelector(`label[for="export-output-${value}"] .export-hint`).textContent = t(writes ? OUTPUT_HINT[value] : "ui.export.output.other_format");
    }
  }
  const heading = document.querySelector("dialog[open] .dialog-title");
  if (heading) {
    heading.textContent = t(FORMAT_TITLE[chosen.layout]);
  }
}

/**
 * Choose a layout (a type of classes) or a format (boxes, polygons and masks).
 * @param {Object} s - the state of the dialog.
 * @param {string} value - the layout or format.
 */
function chooseLayout(s, value) {
  s.chosen.layout = value;
  paintLayout(s);
}

/**
 * Choose the output of polygons and masks; the format stays as it is (only a format that writes it can be chosen).
 * @param {Object} s - the state of the dialog.
 * @param {string} value - `instance` or `semantic`.
 */
function chooseOutput(s, value) {
  s.chosen.output = value;
  paintLayout(s);
}

/**
 * Build the block of the layout: the output, the format line and its switcher (boxes, polygons and masks), or the
 * radio buttons of the layouts (a type of classes).
 * @param {Object} s - the state of the dialog.
 * @returns {HTMLElement} the block.
 */
function layoutBlock(s) {
  if (!s.boxes) {
    return el("div", { class: "form" }, s.layoutHelp, s.otherFormat, s.switcher);
  }
  const outputs = Object.keys(OUTPUT_FORMATS).map((value) => [value, t(OUTPUT_TEXT[value]), t(OUTPUT_HINT[value])]);
  s.outputBlock = s.shapes
    ? el("fieldset", { class: "labeled-conflicts export-output" }, el("legend", { class: "field-label", text: t("ui.export.output.title") }), ...radios("output", outputs, s.chosen.output, (value) => chooseOutput(s, value)))
    : null;
  const written = el("details", { class: "export-written" }, el("summary", { text: t("ui.export.written") }), s.layoutDetail, el("p", { class: "muted", text: t(NEVER[s.kind]) }));
  return el("div", { class: "form" }, s.outputBlock, s.layoutHelp, s.otherFormat, s.switcher, written);
}

/**
 * Build the block of the scope: all images, the labelled ones or the selection, with their counts.
 * @param {Object} s - the state of the dialog.
 * @returns {HTMLElement} the block.
 */
function scopeBlock(s) {
  const { counts, selected } = s;
  const scopes = [["all", counts ? counts.total_images : null], ["labeled", counts ? counts.labeled : null], ["selected", selected.length]];
  const items = scopes.map(([value, count]) => [value, t(SCOPE_TEXT[value]), value === "selected" && count === 0 ? t("ui.export.selected_none") : count === null ? "" : t("ui.export.images", { count, shown: formatNumber(count) }), value === "selected" && selected.length === 0]);
  const states = s.boxes ? el("p", { class: "muted export-states", hidden: !counts?.status, text: counts?.status ? statesText(counts) : "" }) : null;
  return el("fieldset", { class: "labeled-conflicts" }, el("legend", { class: "field-label", text: t("ui.export.scope.title") }), ...radios("scope", items, s.chosen.scope, (value) => (s.chosen.scope = value)), states);
}

/**
 * Build the body of the dialog.
 * @param {Object} s - the state of the dialog.
 * @returns {HTMLElement} the body.
 */
function bodyOf(s) {
  const { boxes, kind, task, project } = s;
  s.plain.append(scopeBlock(s), ...(s.shapes ? [] : [el("label", { class: "check", for: "export-reference" }, s.reference, el("span", { text: t(boxes ? "ui.export.reference" : "ui.export.reference_images") }))]));
  return el(
    "div",
    { class: "form" },
    el("p", { text: task ? t(boxes ? INTRO_TASK[kind] : "ui.export.intro_task", { name: task.name }) : t(boxes ? INTRO[kind] : "ui.export.intro", { name: project.name }) }),
    el("div", { class: "field" }, el("label", { class: "field-label", for: "export-folder", text: t("ui.export.folder.label") }), s.picker.row, s.error),
    el("p", { class: "muted", id: "export-folder-help", text: t("ui.export.folder.help") }),
    s.plain,
    layoutBlock(s),
    s.videoField,
    s.exactLine,
    el("label", { class: "check", for: "export-masks", hidden: boxes || !offersMasks(project) }, s.masks, el("span", { text: t("ui.export.masks") })),
    boxes ? null : el("p", { class: "muted", text: t("ui.export.never_plain") }),
    boxes ? null : el("details", { class: "export-written" }, el("summary", { text: t("ui.export.written") }), el("p", { class: "muted", text: t("ui.export.never") })),
    s.general,
  );
}

/**
 * Keep what was chosen for the next export.
 * @param {Object} s - the state of the dialog.
 * @param {string} typed - the folder.
 */
function remember(s, typed) {
  writeSetting(exportFolderKey(s.project.id), typed);
  writeSetting(s.boxes ? FORMAT_KEY : LAYOUT_KEY, s.chosen.layout);
  if (s.shapes) {
    writeSetting(OUTPUT_KEY, s.chosen.output);
  }
  if (!s.boxes && offersMasks(s.project)) {
    writeSetting(MASKS_KEY, s.masks.checked ? "on" : "off");
  }
}

/**
 * Ask the server to export.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the server refused.
 */
async function start(s) {
  const { error, folder, chosen, boxes, project } = s;
  error.textContent = "";
  error.removeAttribute("title");
  s.general.textContent = "";
  folder.removeAttribute("aria-invalid");
  const typed = folder.value.trim();
  const track = TRACK_FORMATS.includes(chosen.layout);
  if (isBlankPath(typed)) {
    touch(s);
    folder.focus();
    return false;
  }
  try {
    const job = await api(`/api/projects/${project.id}/export`, {
      method: "POST",
      body: exportBody({ folder: typed, scope: chosen.scope, layout: boxes ? null : chosen.layout, masks: !boxes && offersMasks(project) && s.masks.checked, ids: s.selected, confirmed: s.warning.confirmed(typed), type: project.type, task: s.task?.id ?? null, format: boxes ? chosen.layout : null, output: chosen.output, reference: !s.shapes && !track && s.reference.checked, exact: !s.exactLine.hidden && s.exact.checked, video: track ? s.videoSelect.value : null }),
      quiet: true,
    });
    remember(s, typed);
    window.setTimeout(() => s.onStarted(job), 0);
    return undefined;
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    s.warning.note(failure, typed);
    if (!aboutTheFolder(failure)) {
      s.general.textContent = errorText(failure);
      return false;
    }
    error.textContent = errorText(failure);
    error.title = errorText(failure);
    folder.setAttribute("aria-invalid", "true");
    folder.focus();
    return false;
  }
}

/**
 * Show the empty-path message once the field was edited or the export was tried; the start button stays enabled.
 * @param {Object} s - the state of the dialog.
 */
function check(s) {
  const blank = isBlankPath(s.folder.value);
  s.error.textContent = blank && s.touched ? t("ui.export.folder.empty") : "";
  if (blank && s.touched) {
    s.folder.setAttribute("aria-invalid", "true");
  } else {
    s.folder.removeAttribute("aria-invalid");
  }
}

/**
 * Note that the person edited the field (or tried to export) and check it.
 * @param {Object} s - the state of the dialog.
 */
function touch(s) {
  s.touched = true;
  check(s);
}

/**
 * Count the images kept to measure that an export of classes leaves out (an export of annotation files keeps them).
 * @param {{reference?: {total: number}}} summary - the label summary of the type.
 * @param {boolean} boxes - true for an export in a format of annotation files.
 * @param {boolean} asked - true when "Also export the images kept to measure" is ticked.
 * @returns {number} how many images are left out.
 */
export function leftOut(summary, boxes, asked) {
  return boxes || asked ? 0 : (summary.reference?.total ?? 0);
}

/**
 * Write the counts of the project into the options once they arrive (the dialog opens at once).
 * @param {HTMLDialogElement} element - the dialog.
 * @param {Object} summary - the label summary of the type.
 * @param {number} [left] - the images kept to measure that the export leaves out (classes, when not asked for).
 */
function fillCounts(element, summary, left = 0) {
  for (const [value, count] of [["all", summary.total_images - left], ["labeled", summary.labeled]]) {
    const hint = element.querySelector(`label[for="export-scope-${value}"] .export-hint`);
    if (hint) {
      const note = value === "all" && left > 0 ? ` · ${t("ui.export.card.sum.left_out", { count: left })}` : "";
      hint.textContent = t("ui.export.images", { count, shown: formatNumber(count) }) + note;
    }
  }
  const reference = element.querySelector('label[for="export-reference"]');
  if (reference) {
    reference.hidden = (summary.reference?.total ?? 0) === 0;  // nothing is kept to measure: the box would change nothing
  }
  const states = element.querySelector(".export-states");
  if (states && summary.status) {
    states.textContent = statesText(summary);
    states.hidden = false;
  }
}

/**
 * Offer the formats of a video once the project is known to have one: the video to write is chosen in a list.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<void>} resolves once the list is filled (without videos, or when they cannot be read, the formats stay hidden).
 */
async function loadVideos(s) {
  const reply = await api(`/api/projects/${s.project.id}/videos`, { quiet: true }).catch(() => null);
  s.videos = Array.isArray(reply?.videos) ? reply.videos : [];
  s.videoSelect.replaceChildren(...s.videos.map((video) => el("option", { value: video.id, text: t("ui.export.video.option", { name: video.name, count: video.frames, shown: formatNumber(video.frames) }) })));
  paintLayout(s);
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
export function openExportDialog(options) {
  const s = createState(options);
  const body = bodyOf(s);
  paintLayout(s);
  s.folder.addEventListener("keydown", confirmOnEnter);
  const title = t(FORMAT_TITLE[s.chosen.layout]);
  const dialog = openDialog({ title, body, initialFocus: "#export-folder", actions: [{ label: t("ui.export.start"), kind: "primary", onClick: () => start(s) }] });
  if (!s.task) {
    const { project } = s;
    // without the counts the options stay as they are
    api(`${typePath(project.id, project.type)}/labels/summary`, { quiet: true }).then((summary) => {
      const paint = () => fillCounts(dialog.element, summary, leftOut(summary, s.boxes, s.reference.checked));
      s.reference.addEventListener("change", paint);
      paint();
    }, () => undefined);
  }
  if (s.tracks) {
    loadVideos(s);
  }
  s.folder.addEventListener("input", () => touch(s));
  check(s);
}
