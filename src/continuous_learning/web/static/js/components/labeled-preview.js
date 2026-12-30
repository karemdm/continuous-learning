/**
 * The second dialog of the labelled import (classes from folders or a CSV): the settings of the source (the level of
 * the folders, or the columns and the delimiter of the CSV), the table of names, what the images are for, what to do
 * with an image that already has a class, and the apply. Every setting reads the preview again.
 * @module components/labeled-preview
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { ANOMALY, offersMasks } from "../shell/types.js";
import { newClassesText, paintPrefix, reloadPreview } from "./import-preview.js";
import { openLabeledImport } from "./labeled-dialog.js";
import { createMappingTable } from "./labeled-mapping.js";
import { KEEP_TO_MEASURE, createPurposeChooser } from "./labeled-purpose.js";
import { createTaskFields } from "./task-fields.js";

const UNCLASSIFIED_TEXT = { folder: "ui.labeled.unclassified.folder", csv: "ui.labeled.unclassified.csv" };
const CONFLICT_TEXT = { keep: "ui.labeled.conflicts.keep", replace: "ui.labeled.conflicts.replace" };
const LEVEL_TEXT = {
  root_first: "ui.labeled.level.root_first",
  root_deeper: "ui.labeled.level.root_deeper",
  file_parent: "ui.labeled.level.file_parent",
  file_grand: "ui.labeled.level.file_grand",
  file_higher: "ui.labeled.level.file_higher",
};
const DELIMITERS = [["", "ui.labeled.csv.auto"], [",", "ui.labeled.csv.comma"], [";", "ui.labeled.csv.semicolon"], ["\t", "ui.labeled.csv.tab"]];

/** Do nothing (the purpose chooser needs a callback, and the summary reads its values when it paints). */
function ignore() {}

/**
 * Build the request of a preview or of the apply for a source.
 * @param {Object} state - the source and its settings.
 * @returns {{kind: string, body: Object}} the kind (folder or csv) and the fields every request of it has.
 */
function sourceBody(state) {
  if (state.kind === "csv") {
    const body = { path: state.path, strip_prefix: state.stripPrefix, type: state.type };
    if (state.fileColumn) {
      body.file_column = state.fileColumn;
    }
    if (state.classColumn) {
      body.class_column = state.classColumn;
    }
    if (state.delimiter) {
      body.delimiter = state.delimiter;
    }
    return { kind: "csv", body };
  }
  const body = { path: state.path, detect_masks: state.detectMasks, strip_prefix: state.stripPrefix, confirmed: Boolean(state.confirmed), type: state.type };
  if (state.anchor) {
    body.anchor = state.anchor;
    body.level = state.level;
  }
  return { kind: "folder", body };
}

/**
 * Read a preview from the server.
 * @param {string} projectId - the project.
 * @param {Object} state - the source and its settings.
 * @returns {Promise<Object>} the preview as the API gives it.
 * @throws {ApiError} when the server refuses the source.
 */
export function requestPreview(projectId, state) {
  const { kind, body } = sourceBody(state);
  return api(`/api/projects/${projectId}/labeled-import/${kind}/preview`, { method: "POST", body, quiet: true });
}

/**
 * Write the text of a level of folders.
 * @param {{anchor: string, level: number, names: number, example: string}} item - the level.
 * @param {boolean} suggested - true for the level the server suggests.
 * @returns {string} for example "The grandparent folder of the image (for example MT_Crack): 6 names".
 */
function levelText(item, suggested) {
  const kind = item.anchor === "root" ? (item.level === 1 ? "root_first" : "root_deeper") : item.level === 1 ? "file_parent" : item.level === 2 ? "file_grand" : "file_higher";
  const text = `${t(LEVEL_TEXT[kind], { level: item.level, example: item.example })} · ${t("ui.labeled.level.names", { count: item.names })}`;
  return suggested ? `${text} ${t("ui.labeled.level.suggested")}` : text;
}

/**
 * Say what to do with a folder that this app exported, when the plain folder import is not the best way.
 * @param {{layout: string, root: string, csv: string, is_root: boolean}|null} found - what the preview found.
 * @returns {HTMLElement[]} the note, or nothing for any other folder (and for an export chosen at its root).
 */
function exportNote(found) {
  if (!found) {
    return [];
  }
  if (!found.is_root) {
    return [el("p", { class: "muted", role: "status", text: t("ui.labeled.export.images_only", { root: found.root }) })];
  }
  return found.layout === "csv" ? [el("p", { class: "muted", role: "status", text: t("ui.labeled.export.csv", { csv: found.csv }) })] : [];
}

/**
 * Build a `<select>` from pairs.
 * @param {string} id - the id (the label points at it).
 * @param {Array<[string, string]>} options - value and text of each option.
 * @param {string} value - the value to select.
 * @param {Function} onChange - called with the new value.
 * @returns {HTMLSelectElement} the select.
 */
function makeSelect(id, options, value, onChange) {
  const select = el("select", { class: "input", id }, ...options.map(([optionValue, text]) => el("option", { value: optionValue, text })));
  select.value = value;
  select.addEventListener("change", () => onChange(select.value));
  return select;
}

/**
 * Wrap a control with its label.
 * @param {string} id - the id of the control.
 * @param {string} text - the label.
 * @param {HTMLElement} control - the control.
 * @returns {HTMLElement} the field.
 */
function field(id, text, control) {
  return el("div", { class: "field" }, el("label", { class: "field-label", for: id, text }), control);
}

/**
 * List the CSV rows whose file was not found.
 * @param {Object} data - the preview.
 * @returns {HTMLElement[]} nothing, or a closed `<details>` with the names.
 */
function missingList(data) {
  if (!data.missing_count) {
    return [];
  }
  const items = data.missing.map((name) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: name })));
  if (data.missing_count > data.missing.length) {
    items.push(el("li", { class: "muted", text: t("ui.report.more_not_listed", { count: data.missing_count - data.missing.length }) }));
  }
  return [
    el(
      "details",
      { class: "refused-details" },
      el("summary", { class: "btn btn-secondary", text: t("ui.labeled.missing", { count: data.missing_count }) }),
      el("ul", { class: "refused-list" }, ...items),
    ),
  ];
}

/**
 * Make the state of the second dialog: what it was given, the options the person chooses and the widgets of the form.
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project.
 * @param {Object} state - the source and its settings.
 * @param {Object} first - the first preview.
 * @param {Function} onStarted - called with the queued job after the dialog closed.
 * @param {Array<{name: string, images: number}>} tasks - the tasks of the project (with no image, no image can already
 *   have a class).
 * @returns {Object} the state.
 */
function createPreviewState(project, state, first, onStarted, tasks) {
  const classes = project.classes ?? [];
  const anomaly = project.type === ANOMALY;
  const normal = anomaly ? classes.find((item) => item.reserved) : null;
  const s = { project, state, onStarted, tasks, current: first, serial: 0, handle: null };
  s.options = { conflicts: "keep", unclassified: state.kind === "csv" ? "import" : "skip" };
  s.teachKeys = normal ? new Set([`id:${normal.id}`]) : null;  // the model of the anomaly type learns from Normal images only
  s.taskFields = createTaskFields({ projectId: project.id, tasks, idPrefix: "labeled-task" });
  s.failure = el("p", { class: "field-error", role: "alert" });
  s.facts = el("p", { class: "labeled-facts" });
  s.summary = el("p", { class: "labeled-summary", role: "status" });
  s.settings = el("div", { class: "labeled-settings" });
  s.prefix = el("div", { class: "notice-info", hidden: true });
  s.missing = el("div");
  s.purpose = createPurposeChooser({ onChange: ignore, anomaly, keep: KEEP_TO_MEASURE });
  s.table = createMappingTable({ classes, onChange: () => paintSummary(s) });
  buildOptions(s);
  s.body = el(
    "div",
    { class: "form labeled" },
    s.facts,
    s.settings,
    s.prefix,
    s.table.element,
    s.summary,
    s.purpose.element,
    // an image can already have a class only in a project that has images
    el("fieldset", { class: "labeled-conflicts", hidden: !tasks.some((task) => task.images > 0) }, el("legend", { class: "field-label", text: t("ui.labeled.conflicts.title") }), ...s.conflicts),
    s.unclassifiedRow,
    s.missing,
    s.taskFields.element,
    s.failure,
  );
  return s;
}

/**
 * Build the options of the second dialog: what to do with an image that already has a class, and whether the images
 * with no class are imported too.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function buildOptions(s) {
  s.conflicts = ["keep", "replace"].map((value) => {
    const input = el("input", { type: "radio", name: "labeled-conflicts", id: `labeled-conflicts-${value}`, value });
    input.checked = s.options.conflicts === value;
    input.addEventListener("change", () => {
      s.options.conflicts = value;
    });
    return el("label", { class: "check", for: input.id }, input, el("span", { text: t(CONFLICT_TEXT[value]) }));
  });
  const unclassified = el("input", { type: "checkbox", id: "labeled-unclassified" });
  unclassified.checked = s.options.unclassified === "import";
  unclassified.addEventListener("change", () => {
    s.options.unclassified = unclassified.checked ? "import" : "skip";
  });
  s.unclassifiedRow = el("label", { class: "check", for: "labeled-unclassified" }, unclassified, el("span"));
}

/**
 * Open the second dialog: the settings, the table of names and the apply.
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project.
 * @param {Object} state - the source and its settings.
 * @param {Object} first - the first preview.
 * @param {Function} onStarted - called with the queued job after the dialog closed.
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 */
export function openPreview(project, state, first, onStarted, tasks) {
  const s = createPreviewState(project, state, first, onStarted, tasks);
  const closed = new AbortController();  // the language is followed while the dialog is open
  s.handle = openDialog({
    onClose: () => closed.abort(),
    title: t("ui.labeled.preview_title"),
    body: s.body,
    closeButton: false,  // as the preview of boxes: Back at the start, the import last (the X and Esc close)
    actions: [
      { label: t("ui.labeled.back"), kind: "secondary", start: true, onClick: () => window.setTimeout(() => openLabeledImport(project, onStarted, { ...state, stripPrefix: false }, tasks), 0) },
      { label: t("ui.labeled.apply"), kind: "primary", onClick: () => apply(s) },
    ],
  });
  s.handle.element.classList.add("dialog-wide");
  paint(s);
  document.addEventListener("cl:language", () => (s.table.refresh(), s.purpose.refresh(), paintSummary(s)), { signal: closed.signal });
}

/**
 * Write the live summary of what the choices will do.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paintSummary(s) {
  const sum = s.table.summary(s.current.sets ?? null);
  s.summary.textContent = t("ui.labeled.summary", {
    count: sum.images,
    images: formatNumber(sum.images),
    labelled: formatNumber(sum.labelled),
    unlabeled: formatNumber(sum.unlabeled),
    ignored: formatNumber(sum.ignored),
  });
  if (sum.unassigned > 0) {
    s.summary.textContent += ` ${t("ui.labeled.unassigned")}`;
  }
  if (s.current.unreadable > 0) {
    s.summary.textContent += ` ${t("ui.labeled.unreadable", { count: s.current.unreadable })}`;
  }
  s.purpose.hide(sum.labelled === 0);
  s.purpose.paint(s.table.classTotals(), Infinity, s.teachKeys);
  s.summary.textContent += newClassesText(sum.created);
}

/**
 * Read the preview again after a setting changed.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 * @returns {Promise<void>} resolves when the preview is shown or the refusal is written.
 */
function reload(s) {
  return reloadPreview(s, requestPreview, repaint);
}

/**
 * Draw a preview read again: the controls of a folder are kept (the one that changed keeps its focus).
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function repaint(s) {
  paint(s, true);
}

/**
 * Change settings of the source and read the preview again.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 * @param {Object} change - the fields of the source that change.
 */
function setSource(s, change) {
  Object.assign(s.state, change);
  reload(s);
}

/**
 * Draw the settings of a folder: the level of the folder that gives the class (a line, not a choice, when only one
 * level gives names) and the masks next to the images.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paintFolderSettings(s) {
  const { current } = s;
  const levels = current.levels.map((item) => [`${item.anchor}:${item.level}`, levelText(item, item.anchor === current.suggested.anchor && item.level === current.suggested.level)]);
  const level = makeSelect("labeled-level", levels, `${current.anchor}:${current.level}`, (value) => {
    const [anchor, number] = value.split(":");
    setSource(s, { anchor, level: Number(number) });
  });
  const masks = el("input", { type: "checkbox", id: "labeled-masks2" });
  masks.checked = s.state.detectMasks;
  masks.addEventListener("change", () => setSource(s, { detectMasks: masks.checked }));
  const masksRow2 = offersMasks(s.project) ? [el("label", { class: "check", for: "labeled-masks2" }, masks, el("span", { text: t("ui.data.folder.masks") }))] : [];
  const only = current.levels.length === 1 ? levelText(current.levels[0], false) : "";
  const levelRow = only  // one level gives these names: nothing to choose, only said
    ? el("p", { class: "muted", "data-labeled-level": "", text: `${t("ui.labeled.level.label")} ${only}` })
    : field("labeled-level", t("ui.labeled.level.label"), level);
  s.settings.append(levelRow, ...masksRow2, ...exportNote(current.export));
}

/**
 * Draw the settings of a CSV: the file column, the class column and the delimiter.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paintCsvSettings(s) {
  const { current } = s;
  const columns = current.columns.map((name) => [name, name || t("ui.labeled.csv.unnamed")]);
  const picks = [
    ["file", "ui.labeled.csv.file_column", current.file_column, "fileColumn"],
    ["class", "ui.labeled.csv.class_column", current.class_column, "classColumn"],
  ].map(([key, text, value, prop]) =>
    field(`labeled-${key}-column`, t(text), makeSelect(`labeled-${key}-column`, columns, value, (chosen) => setSource(s, { [prop]: chosen }))),
  );
  const delimiter = makeSelect("labeled-delimiter", DELIMITERS.map(([value, key]) => [value, t(key)]), s.state.delimiter ?? "", (value) => {
    setSource(s, { delimiter: value || null, fileColumn: null, classColumn: null });
  });
  const note = current.guessed === false ? [el("p", { class: "muted", role: "status", text: t("ui.labeled.csv.not_recognised") })] : [];
  s.settings.append(...note, ...picks, field("labeled-delimiter", t("ui.labeled.csv.delimiter"), delimiter));
}

/**
 * Draw the settings that depend on the kind of source; the control that had the focus keeps it.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paintSettings(s) {
  const focused = document.activeElement?.id;
  s.settings.replaceChildren();
  if (s.state.kind === "folder") {
    paintFolderSettings(s);
  } else {
    paintCsvSettings(s);
  }
  if (focused) {
    document.getElementById(focused)?.focus();
  }
}

/**
 * Say what a folder holds: its images (and masks) by folder name, then the files with no class at the level and the
 * other files, each only when there are some.
 * @param {Object} data - the preview of the folder.
 * @returns {string} the line.
 */
function folderFacts(data) {
  const key = data.total_masks > 0 ? "ui.labeled.facts.folder" : "ui.labeled.facts.plain";
  const parts = [t(key, { count: data.groups.length, images: data.total_images, masks: data.total_masks })];
  if (data.unclassified > 0) {
    parts.push(t("ui.labeled.facts.unclassified", { count: data.unclassified }));
  }
  if (data.ignored > 0) {
    parts.push(t("ui.labeled.facts.ignored", { count: data.ignored }));
  }
  return parts.join(" ");
}

/**
 * Say what a CSV holds: the rows read and their images by class, then the rows without a class when there are some.
 * @param {Object} data - the preview of the CSV.
 * @returns {string} the line.
 */
function csvFacts(data) {
  const line = t("ui.labeled.facts.csv", { count: data.groups.length, images: data.total_images, rows: data.rows });
  return data.unclassified > 0 ? `${line} ${t("ui.labeled.facts.csv_unclassified", { count: data.unclassified })}` : line;
}

/**
 * Draw the numbers, the prefix note, the missing files and the table.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 * @param {boolean} [keepSettings=false] - do not rebuild the controls of a folder (the one that changed keeps its focus).
 */
function paint(s, keepSettings = false) {
  const { current: data, state } = s;
  state.anchor = data.anchor ?? state.anchor;
  state.level = data.level ?? state.level;
  state.fileColumn = data.file_column ?? state.fileColumn;
  state.classColumn = data.class_column ?? state.classColumn;
  if (!keepSettings || state.kind === "csv") {
    paintSettings(s);
  }
  s.facts.textContent = state.kind === "folder" ? folderFacts(data) : csvFacts(data);
  if (data.kept_to_measure > 0) {
    s.facts.textContent += ` ${t("ui.labeled.kept_to_measure", { count: data.kept_to_measure })}`;
  }
  if (data.none_of_these > 0) {
    s.facts.textContent += ` ${t("ui.labeled.none_of_these", { count: data.none_of_these })}`;
  }
  s.unclassifiedRow.hidden = data.unclassified === 0;
  s.unclassifiedRow.lastElementChild.textContent = t(UNCLASSIFIED_TEXT[state.kind], { count: data.unclassified });
  paintPrefix(s, reload);
  s.missing.replaceChildren(...missingList(data));
  s.table.setGroups(data.groups);
}

/**
 * Say why nothing can be imported yet.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 * @returns {string|null} the text of the refusal, or null when the choices can be sent.
 */
function refusal(s) {
  const sum = s.table.summary();
  if (sum.unassigned > 0) {
    return t("ui.labeled.unassigned");
  }
  if (sum.labelled + sum.unlabeled + (s.options.unclassified === "import" ? s.current.unclassified : 0) === 0) {
    return t("ui.labeled.nothing");
  }
  return null;
}

/**
 * Send the choices and start the import.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when nothing can be imported or the API refused.
 */
async function apply(s) {
  s.failure.textContent = "";
  const refused = refusal(s);
  if (refused !== null) {
    s.failure.textContent = refused;
    return false;
  }
  if (!s.taskFields.validate()) {
    return false;
  }
  const { kind, body } = sourceBody(s.state);
  try {
    const job = await api(`/api/projects/${s.project.id}/labeled-import/${kind}`, {
      method: "POST",
      body: { ...body, choices: s.table.choices(), conflicts: s.options.conflicts, unclassified: s.options.unclassified, ...s.purpose.values(), ...s.taskFields.values() },
      quiet: true,
    });
    s.taskFields.remember();
    window.setTimeout(() => s.onStarted(job), 0);
    return undefined;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (!s.taskFields.showError(error, errorText(error))) {
      s.failure.textContent = errorText(error);
    }
    return false;
  }
}
