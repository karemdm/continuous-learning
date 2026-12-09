/**
 * Import images that come with their boxes (bounding boxes) from COCO, YOLO or CVAT XML, or, in a segmentation
 * project, with their polygons and masks from COCO, YOLO-seg, CVAT XML or a folder of mask PNG files (the same
 * dialogs: `openShapesImport`). Two dialogs, each with the usual visible Close.
 *
 * 1. *Source*: the format, the file or folder on the computer where the app runs and, for COCO and CVAT, the
 *    folder of the images when they are not next to the file. "Preview" reads it (nothing is copied).
 * 2. *Preview and mapping*: what was found (images, boxes, the ones that would be marked complete when the files
 *    list every object, an option that is on by default), the boxes
 *    that cannot be used and why, the images that were not found (and, apart, the ones whose name matches several
 *    files), why nothing would be imported when no image was found (the button is then disabled), and the table of class names with what to do
 *    with each (see `labeled-mapping.js`, the same table as the import with classes). Below, what the boxes are
 *    for (teach from a few and keep the rest as a hidden reference, keep all to measure, or teach from all),
 *    and, under "Advanced" (closed, its summary shows the values), what to do when an image already has boxes and
 *    the task. The footer has Back on the left and the import on the right (the X and Esc close). "Import" sends the choices; the new classes are
 *    created by the server and the import runs as any other (progress card, cancel, report).
 *
 * With polygons and masks the preview also says how many masks and polygons were found, that each object is kept
 * as it is, and the names the names file does not have.
 * @module components/boxes/boxes-dialog
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { createFolderWarning } from "../../shell/folder-warning.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { createMappingTable } from "../labeled-mapping.js";
import { createPurposeChooser } from "../labeled-purpose.js";
import { createTaskFields } from "../task-fields.js";

/** The formats of boxes, in the order of the radio buttons; each is read by the server from a file or a folder. */
export const FORMATS = ["coco", "yolo", "cvat"];
/** The formats of polygons and masks: the same, and a folder of mask PNG files. */
export const SHAPE_FORMATS = ["coco", "yolo", "cvat", "masks"];
/** The formats read from a folder, which has the images inside (no "Folder of the images"). */
const FOLDER_FORMATS = new Set(["yolo", "masks"]);
/** What differs between the import of boxes and the one of polygons and masks. */
const KINDS = {
  boxes: { formats: FORMATS, endpoint: "boxes", unit: "boxes" },
  shapes: { formats: SHAPE_FORMATS, endpoint: "shapes", unit: "shapes" },
};
/** The texts of the import of boxes, by short key. */
const BOX_TEXT = {
  "title": "ui.boximport.title",
  "intro": "ui.boximport.intro",
  "preview_title": "ui.boximport.preview_title",
  "images_folder": "ui.boximport.images_folder",
  "images_folder_help": "ui.boximport.images_folder_help",
  "format.coco": "ui.boximport.format.coco",
  "format.yolo": "ui.boximport.format.yolo",
  "format.cvat": "ui.boximport.format.cvat",
  "path.coco": "ui.boximport.path.coco",
  "path.yolo": "ui.boximport.path.yolo",
  "path.cvat": "ui.boximport.path.cvat",
  "placeholder.coco": "ui.boximport.placeholder.coco",
  "placeholder.yolo": "ui.boximport.placeholder.yolo",
  "placeholder.cvat": "ui.boximport.placeholder.cvat",
  "source_help.coco": "ui.boximport.source_help.coco",
  "source_help.yolo": "ui.boximport.source_help.yolo",
  "source_help.cvat": "ui.boximport.source_help.cvat",
  "empty.coco": "ui.boximport.empty.coco",
  "empty.yolo": "ui.boximport.empty.yolo",
  "empty.cvat": "ui.boximport.empty.cvat",
  "nothing_why.coco": "ui.boximport.nothing_why.coco",
  "nothing_why.yolo": "ui.boximport.nothing_why.yolo",
  "nothing_why.cvat": "ui.boximport.nothing_why.cvat",
  "summary": "ui.boximport.summary",
  "refused": "ui.boximport.refused",
  "all_listed": "ui.boximport.all_listed",
  "all_listed.hint": "ui.boximport.all_listed.hint",
  "unmarked": "ui.boximport.unmarked",
  "complete": "ui.boximport.complete",
  "unlisted": "ui.boximport.unlisted",
  "no_names": "ui.boximport.no_names",
  "conflicts.title": "ui.boximport.conflicts.title",
  "conflicts.keep": "ui.boximport.conflicts.keep",
  "conflicts.replace": "ui.boximport.conflicts.replace",
  "advanced.keep": "ui.boximport.advanced.keep",
  "advanced.replace": "ui.boximport.advanced.replace",
};
/** The texts of the import of polygons and masks: some in its own words, the others shared with the boxes. */
const SHAPE_TEXT = {
  ...BOX_TEXT,
  "title": "ui.shapeimport.title",
  "intro": "ui.shapeimport.intro",
  "preview_title": "ui.shapeimport.preview_title",
  "format.yolo": "ui.shapeimport.format.yolo",
  "format.masks": "ui.shapeimport.format.masks",
  "path.yolo": "ui.shapeimport.path.yolo",
  "path.masks": "ui.shapeimport.path.masks",
  "placeholder.masks": "ui.shapeimport.placeholder.masks",
  "source_help.coco": "ui.shapeimport.source_help.coco",
  "source_help.yolo": "ui.shapeimport.source_help.yolo",
  "source_help.cvat": "ui.shapeimport.source_help.cvat",
  "source_help.masks": "ui.shapeimport.source_help.masks",
  "empty.yolo": "ui.shapeimport.empty.yolo",
  "empty.masks": "ui.shapeimport.empty.masks",
  "nothing_why.masks": "ui.shapeimport.nothing_why.masks",
  "summary": "ui.shapeimport.summary",
  "refused": "ui.shapeimport.refused",
  "all_listed.hint": "ui.shapeimport.all_listed.hint",
  "unmarked": "ui.shapeimport.unmarked",
  "complete": "ui.shapeimport.complete",
  "unlisted": "ui.shapeimport.unlisted",
  "no_names": "ui.shapeimport.no_names",
  "conflicts.title": "ui.shapeimport.conflicts.title",
  "conflicts.keep": "ui.shapeimport.conflicts.keep",
  "conflicts.replace": "ui.shapeimport.conflicts.replace",
  "advanced.keep": "ui.shapeimport.advanced.keep",
  "advanced.replace": "ui.shapeimport.advanced.replace",
};
const CONFLICTS = ["keep", "replace"];
const REASON_TEXT = {
  box_shape: "ui.boximport.reason.box_shape",
  box_crowd: "ui.boximport.reason.box_crowd",
  box_invalid: "ui.boximport.reason.box_invalid",
  box_degenerate: "ui.boximport.reason.box_degenerate",
  box_outside: "ui.boximport.reason.box_outside",
  shape_kind: "ui.shapeimport.reason.shape_kind",
  shape_invalid: "ui.shapeimport.reason.shape_invalid",
  shape_crowd: "ui.shapeimport.reason.shape_crowd",
  shape_empty: "ui.shapeimport.reason.shape_empty",
};

/**
 * Give the key of a text of the dialog: the import of polygons and masks has some in its own words.
 * @param {string} kind - "boxes" or "shapes".
 * @param {string} key - the short key, as `format.coco`.
 * @returns {string} the full key.
 */
function textKey(kind, key) {
  return (kind === "shapes" ? SHAPE_TEXT : BOX_TEXT)[key];
}

/**
 * Give the text of a reason a box or a region cannot be used.
 * @param {string} reason - the reason the server gives.
 * @param {number} count - how many.
 * @returns {string} the text.
 */
export function reasonText(reason, count) {
  return t(REASON_TEXT[reason] ?? REASON_TEXT.box_invalid, { count });
}

/**
 * Tell which import a preview is of.
 * @param {Object} data - the preview.
 * @returns {string} "shapes" when it counts polygons and masks, else "boxes".
 */
function kindOf(data) {
  return data.shapes === undefined ? "boxes" : "shapes";
}

/**
 * Build the request of a preview or of the apply for a source.
 * @param {Object} state - the source and its settings.
 * @returns {Object} the fields every request has: the path, the format, the prefix choice, the confirmation of a
 *   system folder, the annotation type and (COCO and CVAT, when typed) the folder of the images.
 */
function boxesBody(state) {
  const body = { path: state.path, format: state.format, strip_prefix: state.stripPrefix, confirmed: Boolean(state.confirmed), type: state.type };
  if (state.polygonsAsBoxes) {
    body.polygons_as_boxes = true;
  }
  if (!FOLDER_FORMATS.has(state.format) && state.imagesFolder) {
    body.images_folder = state.imagesFolder;
  }
  return body;
}

/**
 * Read a preview from the server.
 * @param {string} projectId - the project.
 * @param {Object} state - the source and its settings.
 * @returns {Promise<Object>} the preview as the API gives it.
 * @throws {ApiError} when the server refuses the source.
 */
function requestPreview(projectId, state) {
  return api(`/api/projects/${projectId}/labeled-import/${KINDS[state.kind ?? "boxes"].endpoint}/preview`, { method: "POST", body: boxesBody(state), quiet: true });
}

/**
 * Open the first dialog: the format and its path.
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project that receives the images and
 *   the annotation type the boxes go to.
 * @param {Function} onStarted - called with the queued job after the dialogs closed.
 * @param {Object} [previous] - the settings to show again (when coming back from the preview).
 * @param {Array<{name: string}>} [tasks] - the tasks of the project (the images go to a new one).
 */
export function openBoxesImport(project, onStarted, previous = null, tasks = []) {
  openSource("boxes", project, onStarted, previous, tasks);
}

/**
 * Open the first dialog of the import of polygons and masks (a segmentation project): the format and its path.
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project that receives the images and
 *   the annotation type the regions go to.
 * @param {Function} onStarted - called with the queued job after the dialogs closed.
 * @param {Object} [previous] - the settings to show again (when coming back from the preview).
 * @param {Array<{name: string}>} [tasks] - the tasks of the project (the images go to a new one).
 */
export function openShapesImport(project, onStarted, previous = null, tasks = []) {
  openSource("shapes", project, onStarted, previous, tasks);
}

/**
 * Open the first dialog: the format and its path.
 * @param {string} kind - "boxes" or "shapes".
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project.
 * @param {Function} onStarted - called with the queued job after the dialogs closed.
 * @param {Object|null} previous - the settings to show again (when coming back from the preview).
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 */
function openSource(kind, project, onStarted, previous, tasks) {
  const kindFormats = KINDS[kind].formats;
  const formatKey = `${kind}_format`;
  const imagesKey = `${kind}_images_folder`;
  const stored = readSetting(formatKey, "coco");
  const state = previous ?? { kind, type: project.type, format: kindFormats.includes(stored) ? stored : "coco", path: "", imagesFolder: "", stripPrefix: false, polygonsAsBoxes: false };
  const text = (key, params) => t(textKey(kind, key), params);
  const warning = createFolderWarning();
  const formats = kindFormats.map((format) => {
    const input = el("input", { type: "radio", name: "boxes-format", id: `boxes-format-${format}`, value: format, "aria-label": text(`format.${format}`) });
    input.checked = state.format === format;
    return { format, input, label: el("label", { class: "check", for: input.id }, input, el("span", { text: text(`format.${format}`) })) };
  });
  const path = el("input", { class: "input", id: "boxes-path", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", "aria-describedby": "boxes-help boxes-error" });
  const label = el("label", { class: "field-label", for: "boxes-path" });
  const help = el("p", { class: "muted", id: "boxes-help" });
  const error = el("p", { class: "field-error", id: "boxes-error", role: "alert" });
  const images = el("input", { class: "input", id: "boxes-images", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", "aria-describedby": "boxes-images-help" });
  const imagesField = el(
    "div",
    { class: "field" },
    el("label", { class: "field-label", for: "boxes-images", text: text("images_folder") }),
    images,
    el("p", { class: "muted", id: "boxes-images-help", text: text("images_folder_help") }),
  );
  const status = el("p", { class: "muted", role: "status" });

  /**
   * Show the texts of the format chosen.
   */
  function paintFormat() {
    label.textContent = text(`path.${state.format}`);
    path.setAttribute("placeholder", text(`placeholder.${state.format}`));
    path.value = readSetting(`${kind}_${state.format}`, "") ?? "";
    help.textContent = text(`source_help.${state.format}`);
    imagesField.hidden = FOLDER_FORMATS.has(state.format);
    error.textContent = "";  // the message was about the path of the other format
    path.removeAttribute("aria-invalid");
  }

  for (const item of formats) {
    item.input.addEventListener("change", () => {
      writeSetting(`${kind}_${state.format}`, path.value.trim());
      state.format = item.format;
      state.polygonsAsBoxes = false;  // only a YOLO folder has the option
      paintFormat();
    });
  }
  images.value = state.imagesFolder || (readSetting(imagesKey, "") ?? "");
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: text("intro") }),
    el("div", { class: "field", role: "radiogroup", "aria-label": t("ui.boximport.format.label") }, ...formats.map((item) => item.label)),
    el("div", { class: "field" }, label, path, error),
    help,
    imagesField,
    status,
  );
  paintFormat();

  /**
   * Read the preview and open the second dialog.
   * @returns {Promise<boolean|undefined>} false (keeps this dialog open) when the server refused the source.
   */
  async function preview() {
    error.textContent = "";
    path.removeAttribute("aria-invalid");
    const typed = path.value.trim();
    if (typed === "") {
      error.textContent = text(`empty.${state.format}`);
      path.setAttribute("aria-invalid", "true");
      path.focus();
      return false;
    }
    const next = { ...state, path: typed, imagesFolder: images.value.trim(), stripPrefix: false, confirmed: warning.confirmed(typed) };
    status.textContent = t("ui.labeled.reading");
    try {
      const data = await requestPreview(project.id, next);
      writeSetting(`${kind}_${next.format}`, typed);
      writeSetting(formatKey, next.format);
      writeSetting(imagesKey, next.imagesFolder);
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

  for (const field of [path, images]) {
    field.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        document.querySelector("dialog[open] .dialog-foot .btn-primary")?.click();
      }
    });
  }
  const first = openDialog({ title: text("title"), body, initialFocus: "#boxes-path", actions: [{ label: t("ui.labeled.preview"), kind: "primary", onClick: preview }] });
  first.element.classList.add("dialog-wide");  // as wide as the preview, so the dialog does not jump
}

/**
 * Build a closed `<details>` with a list.
 * @param {string} summary - the text of the button that opens it.
 * @param {HTMLElement[]} items - the list items.
 * @returns {HTMLElement} the details element.
 */
function details(summary, items) {
  return el("details", { class: "refused-details" }, el("summary", { class: "btn btn-secondary", text: summary }), el("ul", { class: "refused-list" }, ...items));
}

/**
 * List the images the file names that were not found.
 * @param {Object} data - the preview.
 * @returns {HTMLElement[]} nothing, or a closed `<details>` with the names.
 */
function missingList(data) {
  if (!data.missing_count) {
    return [];
  }
  const items = data.missing.map((name) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: name || "?" })));
  if (data.missing_count > data.missing.length) {
    items.push(el("li", { class: "muted", text: t("ui.labeled.missing_more", { count: data.missing_count - data.missing.length }) }));
  }
  return [details(t("ui.boximport.missing", { count: data.missing_count }), items)];
}

/**
 * List the images the file names that match more than one file.
 * @param {Object} data - the preview.
 * @returns {HTMLElement[]} nothing, or a note and a closed `<details>` with the names.
 */
function ambiguousList(data) {
  if (!data.ambiguous_count) {
    return [];
  }
  const items = data.ambiguous.map((name) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: name || "?" })));
  if (data.ambiguous_count > data.ambiguous.length) {
    items.push(el("li", { class: "muted", text: t("ui.labeled.missing_more", { count: data.ambiguous_count - data.ambiguous.length }) }));
  }
  return [
    el("p", { class: "report-note", role: "status", text: t("ui.boximport.ambiguous_note", { count: data.ambiguous_count }) }),
    details(t("ui.boximport.ambiguous_open", { count: data.ambiguous_count }), items),
  ];
}

/**
 * Say why nothing would be imported, with what was looked for (so the person knows what to change).
 * @param {Object} data - the preview.
 * @returns {HTMLElement[]} nothing when at least one image was found, else the reason (and the label files that have no image).
 */
function nothingFound(data) {
  if (data.images > 0) {
    return [];
  }
  const kind = kindOf(data);
  const format = KINDS[kind].formats.includes(data.format) ? data.format : "coco";
  const found = [el("p", { class: "field-error", role: "status", text: t(textKey(kind, `nothing_why.${format}`)) })];
  if (data.orphans > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.nothing_orphans", { count: data.orphans }) }));
  }
  return found;
}

/**
 * Write what the preview found about the boxes that cannot be used and the images the format does not say about.
 * @param {Object} data - the preview.
 * @param {boolean} listed - true when the person says the files list every object of each image.
 * @returns {HTMLElement[]} the notes (each only when it applies).
 */
function notes(data, listed) {
  const kind = kindOf(data);
  const text = (key, params) => t(textKey(kind, key), params);
  const found = [];
  const refused = Object.entries(data.refused).filter(([, count]) => count > 0);
  if (refused.length > 0) {
    found.push(el("p", { class: "report-note", role: "status", text: text("refused", { reasons: refused.map(([reason, count]) => reasonText(reason, count)).join(", ") }) }));
  }
  if (listed && data.complete > 0) {
    found.push(el("p", { class: "muted", role: "status", text: text("complete", { count: data.complete }) }));
  } else if (!listed && data.images > 0) {
    found.push(el("p", { class: "muted", role: "status", text: text("unmarked") }));
  }
  if (data.unlisted > 0) {
    found.push(el("p", { class: "muted", role: "status", text: text("unlisted", { count: data.unlisted }) }));
  }
  if (data.clipped > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.clipped", { count: data.clipped }) }));
  }
  if (FOLDER_FORMATS.has(data.format) && data.names_file === null) {
    found.push(el("p", { class: "muted", role: "status", text: text("no_names") }));
  }
  return found;
}

/**
 * Write what the preview found about the polygons and masks: how they will be stored and the names the names
 * file does not have.
 * @param {Object} data - the preview of polygons and masks.
 * @returns {HTMLElement[]} the notes (each only when it applies).
 */
function shapeNotes(data) {
  const found = [];
  if (data.shapes > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.shapeimport.stored.as_found") }));
  }
  const unknown = data.groups.filter((group) => group.known === false).map((group) => group.name);
  if (unknown.length > 0) {
    const names = unknown.slice(0, 8).join(", ") + (unknown.length > 8 ? "…" : "");
    found.push(el("p", { class: "report-note", role: "status", text: t("ui.shapeimport.unknown", { count: unknown.length, names }) }));
  }
  return found;
}

/**
 * Tell whether the files hold polygons but not one box that can be imported (a YOLO-seg folder read as boxes).
 * Images alone, or marked No object, can still be imported, so this is the only dead end besides no image.
 * @param {Object} data - the preview.
 * @returns {boolean} true when there is no box, no image marked complete and at least one polygon left out.
 */
function onlyShapes(data) {
  return data.boxes === 0 && data.complete === 0 && (data.refused?.box_shape ?? 0) > 0;
}

/**
 * Open the second dialog: the table of names, what the boxes are for and the apply.
 * @param {{id: string, name: string, classes?: Array}} project - the project.
 * @param {Object} state - the source and its settings.
 * @param {Object} first - the first preview.
 * @param {Function} onStarted - called with the queued job after the dialog closed.
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 */
function openPreview(project, state, first, onStarted, tasks) {
  const classes = project.classes ?? [];
  const kind = state.kind ?? "boxes";
  const text = (key, params) => t(textKey(kind, key), params);
  const taskFields = createTaskFields({ projectId: project.id, tasks, idPrefix: "boxes-task" });
  let current = first;
  let serial = 0;
  const options = { conflicts: "keep", allListed: true };
  const failure = el("p", { class: "field-error", role: "alert" });
  const facts = el("p", { class: "labeled-facts" });
  const summary = el("p", { class: "labeled-summary", role: "status" });
  const extra = el("div", { class: "boxes-notes" });
  const prefix = el("div", { class: "notice-info", hidden: true });
  const missing = el("div");
  const purpose = createPurposeChooser({ onChange: () => {} });
  const table = createMappingTable({ classes, onChange: paintSummary, boxes: true, unit: KINDS[kind].unit });
  const conflicts = CONFLICTS.map((value) => {
    const input = el("input", { type: "radio", name: "boxes-conflicts", id: `boxes-conflicts-${value}`, value });
    input.checked = options.conflicts === value;
    input.addEventListener("change", () => {
      options.conflicts = value;
    });
    return el("label", { class: "check", for: input.id }, input, el("span", { text: text(`conflicts.${value}`) }));
  });
  const polygons = el("input", { type: "checkbox", id: "boxes-polygons", "aria-describedby": "boxes-polygons-hint" });
  polygons.checked = Boolean(state.polygonsAsBoxes);
  polygons.addEventListener("change", () => {
    state.polygonsAsBoxes = polygons.checked;
    reload();
  });
  const polygonsField =
    kind === "boxes" && state.format === "yolo"
      ? el(
          "div",
          { class: "labeled-listed" },
          el("label", { class: "check", for: polygons.id }, polygons, el("span", { text: t("ui.boximport.polygons") })),
          el("p", { class: "muted", id: "boxes-polygons-hint", text: t("ui.boximport.polygons.hint") }),
        )
      : null;
  const listed = el("input", { type: "checkbox", id: "boxes-all-listed", "aria-describedby": "boxes-all-listed-hint" });
  listed.checked = options.allListed;
  listed.addEventListener("change", () => {
    options.allListed = listed.checked;
    paintNotes();
  });
  const listedField = el(
    "div",
    { class: "labeled-listed" },
    el("label", { class: "check", for: listed.id }, listed, el("span", { text: text("all_listed") })),
    el("p", { class: "muted", id: "boxes-all-listed-hint", text: text("all_listed.hint") }),
  );
  const advancedSummary = el("summary", {});
  const advanced = el(
    "details",
    { class: "advanced" },
    advancedSummary,
    el("fieldset", { class: "labeled-conflicts" }, el("legend", { class: "field-label", text: text("conflicts.title") }), ...conflicts),
    taskFields.element,
  );
  const body = el(
    "div",
    { class: "form labeled" },
    facts,
    extra,
    prefix,
    table.element,
    summary,
    listedField,
    polygonsField,
    purpose.element,
    missing,
    advanced,
    failure,
  );
  paintAdvanced();

  /**
   * Write the summary line of the closed "Advanced" options with the values they have now.
   */
  function paintAdvanced() {
    const { task_name: name, job_size: size } = taskFields.values();
    advancedSummary.textContent = t("ui.boximport.advanced", {
      task: name ?? t("ui.boximport.advanced.task_new"),
      jobs: size === null ? t("ui.boximport.advanced.one_job") : t("ui.boximport.advanced.job_size", { size }),
      conflicts: text(options.conflicts === "keep" ? "advanced.keep" : "advanced.replace"),
    });
  }
  advanced.addEventListener("input", paintAdvanced);
  advanced.addEventListener("change", paintAdvanced);

  /**
   * Write the live summary of what the choices will do.
   */
  function paintSummary() {
    const sum = table.summary();
    summary.textContent = text("summary", { labelled: formatNumber(sum.labelled), ignored: formatNumber(sum.ignored) });
    purpose.hide(sum.labelled === 0);
    purpose.paint(table.classTotals(), kind === "shapes" ? current.with_shapes : current.with_boxes);
    if (sum.created.length > 0) {
      summary.textContent += ` ${t("ui.labeled.summary_new", { count: sum.created.length, names: sum.created.slice(0, 6).join(", ") + (sum.created.length > 6 ? "…" : "") })}`;
    }
  }

  /**
   * Read the preview again after a setting changed.
   */
  async function reload() {
    serial += 1;
    const mine = serial;
    failure.textContent = "";
    try {
      const data = await requestPreview(project.id, state);
      if (mine === serial) {
        current = data;
        paint();
      }
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
      failure.textContent = errorText(error);
    }
  }

  /**
   * Write the notes about what the preview found and what the option "list every object" does.
   */
  function paintNotes() {
    extra.replaceChildren(...nothingFound(current), ...(kind === "shapes" ? shapeNotes(current) : []), ...notes(current, options.allListed));
  }

  /**
   * Draw the numbers, the notes, the prefix note, the missing images and the table.
   */
  function paint() {
    const data = current;
    facts.textContent =
      kind === "shapes"
        ? t("ui.shapeimport.facts", { images: formatNumber(data.images), withShapes: formatNumber(data.with_shapes), withoutShapes: formatNumber(data.without_shapes), masks: t("ui.shapeimport.count_masks", { count: data.masks }), polygons: t("ui.shapeimport.count_polygons", { count: data.polygons }), count: data.groups.length })
        : t("ui.boximport.facts", { images: formatNumber(data.images), withBoxes: formatNumber(data.with_boxes), withoutBoxes: formatNumber(data.without_boxes), boxes: formatNumber(data.boxes), count: data.groups.length });
    paintNotes();
    if (polygonsField) {
      polygonsField.hidden = !(data.polygons > 0);  // the option is only for a folder that has polygons
    }
    // Nothing would be imported: no image (#331), or only polygons that are left out (#825).
    handle.element.querySelector(".dialog-foot .btn-primary").disabled = data.images === 0 || onlyShapes(data);
    for (const part of [table.element, summary, advanced, listedField]) {
      part.hidden = data.images === 0;  // nothing to map or to set
    }
    prefix.hidden = data.prefix === null;
    if (data.prefix !== null) {
      prefix.replaceChildren(
        el("span", { text: t(state.stripPrefix ? "ui.labeled.prefix.applied" : "ui.labeled.prefix.found", { prefix: data.prefix }) }),
        el("button", {
          type: "button",
          class: "btn btn-secondary",
          text: t(state.stripPrefix ? "ui.labeled.prefix.keep" : "ui.labeled.prefix.strip", { prefix: data.prefix }),
          onclick: () => {
            state.stripPrefix = !state.stripPrefix;
            reload();
          },
        }),
      );
    }
    missing.replaceChildren(...ambiguousList(data), ...missingList(data));
    table.setGroups(data.groups);
  }

  /**
   * Send the choices and start the import.
   * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when nothing can be imported or the API refused.
   */
  async function apply() {
    failure.textContent = "";
    if (current.images === 0 || onlyShapes(current)) {
      failure.textContent = t("ui.boximport.nothing");
      return false;
    }
    if (!taskFields.validate()) {
      advanced.open = true;  // the wrong field is inside
      return false;
    }
    const applyButton = handle.element.querySelector(".dialog-foot .btn-primary");
    const applyLabel = applyButton.textContent;
    applyButton.textContent = t("ui.labeled.starting");  // the button is out of use while the source is read
    try {
      const job = await api(`/api/projects/${project.id}/labeled-import/${KINDS[kind].endpoint}`, {
        method: "POST",
        body: { ...boxesBody(state), choices: table.choices(), conflicts: options.conflicts, all_listed: options.allListed, ...purpose.values(), ...taskFields.values() },
        quiet: true,
      });
      taskFields.remember();
      window.setTimeout(() => onStarted(job), 0);
      return undefined;
    } catch (error) {
      applyButton.textContent = applyLabel;
      if (!(error instanceof ApiError)) {
        throw error;
      }
      if (!taskFields.showError(error, errorText(error))) {
        failure.textContent = errorText(error);
      } else {
        advanced.open = true;
      }
      return false;
    }
  }

  const handle = openDialog({
    title: text("preview_title"),
    body,
    closeButton: false,
    actions: [
      { label: t("ui.labeled.back"), kind: "secondary", onClick: () => window.setTimeout(() => openSource(kind, project, onStarted, { ...state, stripPrefix: false }, tasks), 0) },
      { label: t("ui.labeled.apply"), kind: "primary", onClick: apply },
    ],
  });
  handle.element.classList.add("dialog-wide");
  handle.element.querySelector(".dialog-foot .btn-secondary")?.classList.add("dialog-foot-start");
  paint();
  document.addEventListener("cl:language", () => handle.element.isConnected && (table.refresh(), purpose.refresh()), { once: true });
}
