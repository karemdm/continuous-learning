/**
 * Import images that come with their boxes (bounding boxes) from COCO, YOLO or CVAT XML. Two dialogs, each with
 * the usual visible Close.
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
 * @module components/boxes-dialog
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { createMappingTable } from "./labeled-mapping.js";
import { createPurposeChooser } from "./labeled-purpose.js";
import { createTaskFields } from "./task-fields.js";

/** The formats, in the order of the radio buttons; each is read by the server from a file or a folder. */
export const FORMATS = ["coco", "yolo", "cvat"];
const FORMAT_KEY = "boxes_format";
const PATH_KEYS = { coco: "boxes_coco", yolo: "boxes_yolo", cvat: "boxes_cvat" };
const IMAGES_KEY = "boxes_images_folder";
const CONFLICTS = ["keep", "replace"];
const FORMAT_TEXT = { coco: "ui.boximport.format.coco", yolo: "ui.boximport.format.yolo", cvat: "ui.boximport.format.cvat" };
const PATH_TEXT = { coco: "ui.boximport.path.coco", yolo: "ui.boximport.path.yolo", cvat: "ui.boximport.path.cvat" };
const PLACEHOLDER_TEXT = { coco: "ui.boximport.placeholder.coco", yolo: "ui.boximport.placeholder.yolo", cvat: "ui.boximport.placeholder.cvat" };
const SOURCE_HELP = { coco: "ui.boximport.source_help.coco", yolo: "ui.boximport.source_help.yolo", cvat: "ui.boximport.source_help.cvat" };
const EMPTY_TEXT = { coco: "ui.boximport.empty.coco", yolo: "ui.boximport.empty.yolo", cvat: "ui.boximport.empty.cvat" };
const NOTHING_TEXT = { coco: "ui.boximport.nothing_why.coco", yolo: "ui.boximport.nothing_why.yolo", cvat: "ui.boximport.nothing_why.cvat" };
const CONFLICT_TEXT = { keep: "ui.boximport.conflicts.keep", replace: "ui.boximport.conflicts.replace" };
const REASON_TEXT = {
  box_shape: "ui.boximport.reason.box_shape",
  box_crowd: "ui.boximport.reason.box_crowd",
  box_invalid: "ui.boximport.reason.box_invalid",
  box_degenerate: "ui.boximport.reason.box_degenerate",
  box_outside: "ui.boximport.reason.box_outside",
};

/**
 * Build the request of a preview or of the apply for a source.
 * @param {Object} state - the source and its settings.
 * @returns {Object} the fields every request has: the path, the format, the prefix choice, the confirmation of a
 *   system folder, the annotation type and (COCO and CVAT, when typed) the folder of the images.
 */
export function boxesBody(state) {
  const body = { path: state.path, format: state.format, strip_prefix: state.stripPrefix, confirmed: Boolean(state.confirmed), type: state.type };
  if (state.format !== "yolo" && state.imagesFolder) {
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
  return api(`/api/projects/${projectId}/labeled-import/boxes/preview`, { method: "POST", body: boxesBody(state), quiet: true });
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
  const stored = readSetting(FORMAT_KEY, "coco");
  const state = previous ?? { type: project.type, format: FORMATS.includes(stored) ? stored : "coco", path: "", imagesFolder: "", stripPrefix: false };
  const warning = createFolderWarning();
  const formats = FORMATS.map((format) => {
    const input = el("input", { type: "radio", name: "boxes-format", id: `boxes-format-${format}`, value: format, "aria-label": t(FORMAT_TEXT[format]) });
    input.checked = state.format === format;
    return { format, input, label: el("label", { class: "check", for: input.id }, input, el("span", { text: t(FORMAT_TEXT[format]) })) };
  });
  const path = el("input", { class: "input", id: "boxes-path", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", "aria-describedby": "boxes-help boxes-error" });
  const label = el("label", { class: "field-label", for: "boxes-path" });
  const help = el("p", { class: "muted", id: "boxes-help" });
  const error = el("p", { class: "field-error", id: "boxes-error", role: "alert" });
  const images = el("input", { class: "input", id: "boxes-images", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", "aria-describedby": "boxes-images-help" });
  const imagesField = el(
    "div",
    { class: "field" },
    el("label", { class: "field-label", for: "boxes-images", text: t("ui.boximport.images_folder") }),
    images,
    el("p", { class: "muted", id: "boxes-images-help", text: t("ui.boximport.images_folder_help") }),
  );
  const status = el("p", { class: "muted", role: "status" });

  /**
   * Show the texts of the format chosen.
   */
  function paintFormat() {
    label.textContent = t(PATH_TEXT[state.format]);
    path.setAttribute("placeholder", t(PLACEHOLDER_TEXT[state.format]));
    path.value = readSetting(PATH_KEYS[state.format], "") ?? "";
    help.textContent = t(SOURCE_HELP[state.format]);
    imagesField.hidden = state.format === "yolo";
  }

  for (const item of formats) {
    item.input.addEventListener("change", () => {
      writeSetting(PATH_KEYS[state.format], path.value.trim());
      state.format = item.format;
      paintFormat();
    });
  }
  images.value = state.imagesFolder || (readSetting(IMAGES_KEY, "") ?? "");
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.boximport.intro") }),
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
      error.textContent = t(EMPTY_TEXT[state.format]);
      path.setAttribute("aria-invalid", "true");
      path.focus();
      return false;
    }
    const next = { ...state, path: typed, imagesFolder: images.value.trim(), stripPrefix: false, confirmed: warning.confirmed(typed) };
    status.textContent = t("ui.labeled.reading");
    try {
      const data = await requestPreview(project.id, next);
      writeSetting(PATH_KEYS[next.format], typed);
      writeSetting(FORMAT_KEY, next.format);
      writeSetting(IMAGES_KEY, next.imagesFolder);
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

  path.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      document.querySelector("dialog[open] .dialog-foot .btn-primary")?.click();
    }
  });
  openDialog({ title: t("ui.boximport.title"), body, initialFocus: "#boxes-path", actions: [{ label: t("ui.labeled.preview"), kind: "primary", onClick: preview }] });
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
  const found = [el("p", { class: "field-error", role: "status", text: t(NOTHING_TEXT[data.format] ?? NOTHING_TEXT.coco) })];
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
  const found = [];
  const refused = Object.entries(data.refused).filter(([, count]) => count > 0);
  if (refused.length > 0) {
    found.push(el("p", { class: "report-note", role: "status", text: t("ui.boximport.refused", { reasons: refused.map(([reason, count]) => t(REASON_TEXT[reason] ?? REASON_TEXT.box_invalid, { count })).join(", ") }) }));
  }
  if (listed && data.complete > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.complete", { count: data.complete }) }));
  } else if (!listed && data.images > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.unmarked") }));
  }
  if (data.unlisted > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.unlisted", { count: data.unlisted }) }));
  }
  if (data.clipped > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.clipped", { count: data.clipped }) }));
  }
  if (data.format === "yolo" && data.names_file === null) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.no_names") }));
  }
  return found;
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
  const table = createMappingTable({ classes, onChange: paintSummary, boxes: true });
  const conflicts = CONFLICTS.map((value) => {
    const input = el("input", { type: "radio", name: "boxes-conflicts", id: `boxes-conflicts-${value}`, value });
    input.checked = options.conflicts === value;
    input.addEventListener("change", () => {
      options.conflicts = value;
    });
    return el("label", { class: "check", for: input.id }, input, el("span", { text: t(CONFLICT_TEXT[value]) }));
  });
  const listed = el("input", { type: "checkbox", id: "boxes-all-listed", "aria-describedby": "boxes-all-listed-hint" });
  listed.checked = options.allListed;
  listed.addEventListener("change", () => {
    options.allListed = listed.checked;
    paintNotes();
  });
  const listedField = el(
    "div",
    { class: "labeled-listed" },
    el("label", { class: "check", for: listed.id }, listed, el("span", { text: t("ui.boximport.all_listed") })),
    el("p", { class: "muted", id: "boxes-all-listed-hint", text: t("ui.boximport.all_listed.hint") }),
  );
  const advancedSummary = el("summary", {});
  const advanced = el(
    "details",
    { class: "advanced" },
    advancedSummary,
    el("fieldset", { class: "labeled-conflicts" }, el("legend", { class: "field-label", text: t("ui.boximport.conflicts.title") }), ...conflicts),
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
      conflicts: t(options.conflicts === "keep" ? "ui.boximport.advanced.keep" : "ui.boximport.advanced.replace"),
    });
  }
  advanced.addEventListener("input", paintAdvanced);
  advanced.addEventListener("change", paintAdvanced);

  /**
   * Write the live summary of what the choices will do.
   */
  function paintSummary() {
    const sum = table.summary();
    summary.textContent = t("ui.boximport.summary", { labelled: formatNumber(sum.labelled), ignored: formatNumber(sum.ignored) });
    purpose.hide(sum.labelled === 0);
    purpose.paint(table.classTotals(), current.with_boxes);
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
    extra.replaceChildren(...nothingFound(current), ...notes(current, options.allListed));
  }

  /**
   * Draw the numbers, the notes, the prefix note, the missing images and the table.
   */
  function paint() {
    const data = current;
    facts.textContent = t("ui.boximport.facts", { images: formatNumber(data.images), withBoxes: formatNumber(data.with_boxes), withoutBoxes: formatNumber(data.without_boxes), boxes: formatNumber(data.boxes), count: data.groups.length });
    paintNotes();
    handle.element.querySelector(".dialog-foot .btn-primary").disabled = data.images === 0;  // nothing would be imported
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
    if (current.images === 0) {
      failure.textContent = t("ui.boximport.nothing");
      return false;
    }
    if (!taskFields.validate()) {
      advanced.open = true;  // the wrong field is inside
      return false;
    }
    try {
      const job = await api(`/api/projects/${project.id}/labeled-import/boxes`, {
        method: "POST",
        body: { ...boxesBody(state), choices: table.choices(), conflicts: options.conflicts, all_listed: options.allListed, ...purpose.values(), ...taskFields.values() },
        quiet: true,
      });
      taskFields.remember();
      window.setTimeout(() => onStarted(job), 0);
      return undefined;
    } catch (error) {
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
    title: t("ui.boximport.preview_title"),
    body,
    closeButton: false,
    actions: [
      { label: t("ui.labeled.back"), kind: "secondary", onClick: () => window.setTimeout(() => openBoxesImport(project, onStarted, { ...state, stripPrefix: false }, tasks), 0) },
      { label: t("ui.labeled.apply"), kind: "primary", onClick: apply },
    ],
  });
  handle.element.classList.add("dialog-wide");
  handle.element.querySelector(".dialog-foot .btn-secondary")?.classList.add("dialog-foot-start");
  paint();
  document.addEventListener("cl:language", () => handle.element.isConnected && (table.refresh(), purpose.refresh()), { once: true });
}
