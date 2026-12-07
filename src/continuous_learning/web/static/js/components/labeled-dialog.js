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
 *    cancel, report).
 * @module components/labeled-dialog
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { ANOMALY, offersMasks } from "../shell/types.js";
import { createMappingTable } from "./labeled-mapping.js";
import { createPurposeChooser } from "./labeled-purpose.js";
import { createTaskFields } from "./task-fields.js";

const PATH_KEYS = { folder: "labeled_folder", csv: "labeled_csv" };
const KIND_KEY = "labeled_kind";
const MASKS_KEY = "import_folder_masks";
const KIND_TEXT = { folder: "ui.labeled.kind.folder", csv: "ui.labeled.kind.csv" };
const PATH_TEXT = { folder: "ui.labeled.path.folder", csv: "ui.labeled.path.csv" };
const PLACEHOLDER_TEXT = { folder: "ui.labeled.placeholder.folder", csv: "ui.labeled.placeholder.csv" };
const SOURCE_HELP = { folder: "ui.labeled.source_help.folder", csv: "ui.labeled.source_help.csv" };
const EMPTY_TEXT = { folder: "ui.labeled.empty.folder", csv: "ui.labeled.empty.csv" };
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

/**
 * Write the text of a level of folders.
 * @param {{anchor: string, level: number, names: number, example: string}} item - the level.
 * @param {boolean} suggested - true for the level the server suggests.
 * @returns {string} for example "The grandparent folder of the image (for example MT_Crack): 6 names".
 */
export function levelText(item, suggested) {
  const kind = item.anchor === "root" ? (item.level === 1 ? "root_first" : "root_deeper") : item.level === 1 ? "file_parent" : item.level === 2 ? "file_grand" : "file_higher";
  const text = `${t(LEVEL_TEXT[kind], { level: item.level, example: item.example })} · ${t("ui.labeled.level.names", { count: item.names })}`;
  return suggested ? `${text} ${t("ui.labeled.level.suggested")}` : text;
}

/**
 * Build the request of a preview or of the apply for a source.
 * @param {Object} state - the source and its settings.
 * @returns {{kind: string, body: Object}} the kind (folder or csv) and the fields every request of it has.
 */
export function sourceBody(state) {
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
function requestPreview(projectId, state) {
  const { kind, body } = sourceBody(state);
  return api(`/api/projects/${projectId}/labeled-import/${kind}/preview`, { method: "POST", body, quiet: true });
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
    detectMasks: offersMasks(project) && readSetting(MASKS_KEY, "on") !== "off",  // a project without segmentation is not asked
    stripPrefix: false,
  };
  state.path = readSetting(PATH_KEYS[state.kind], "") ?? "";
  const warning = createFolderWarning();
  const kinds = ["folder", "csv"].map((kind) => {
    const input = el("input", { type: "radio", name: "labeled-kind", id: `labeled-kind-${kind}`, value: kind });
    input.checked = state.kind === kind;
    return { kind, input, label: el("label", { class: "check", for: input.id }, input, el("span", { text: t(KIND_TEXT[kind]) })) };
  });
  const path = el("input", { class: "input", id: "labeled-path", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", "aria-describedby": "labeled-help labeled-error" });
  const label = el("label", { class: "field-label", for: "labeled-path" });
  const help = el("p", { class: "muted", id: "labeled-help" });
  const error = el("p", { class: "field-error", id: "labeled-error", role: "alert" });
  const masks = el("input", { type: "checkbox", id: "labeled-masks" });
  masks.checked = state.detectMasks;
  const masksRow = el("label", { class: "check", for: "labeled-masks" }, masks, el("span", { text: t("ui.data.folder.masks") }));
  const status = el("p", { class: "muted", role: "status" });

  /**
   * Show the texts of the kind chosen.
   */
  function paintKind() {
    label.textContent = t(PATH_TEXT[state.kind]);
    path.setAttribute("placeholder", t(PLACEHOLDER_TEXT[state.kind]));
    path.value = readSetting(PATH_KEYS[state.kind], "") ?? "";
    help.textContent = t(SOURCE_HELP[state.kind]);
    masksRow.hidden = state.kind !== "folder" || !offersMasks(project);
  }

  for (const item of kinds) {
    item.input.addEventListener("change", () => {
      state.path = path.value;
      writeSetting(PATH_KEYS[state.kind], path.value.trim());
      state.kind = item.kind;
      paintKind();
    });
  }
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.labeled.intro") }),
    el("div", { class: "field", role: "radiogroup", "aria-label": t("ui.labeled.kind.label") }, ...kinds.map((item) => item.label)),
    el("div", { class: "field" }, label, path, error),
    help,
    masksRow,
    status,
  );
  paintKind();

  /**
   * Read the preview and open the second dialog.
   * @returns {Promise<boolean|undefined>} false (keeps this dialog open) when the server refused the source.
   */
  async function preview() {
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
      writeSetting(PATH_KEYS[next.kind], typed);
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

  path.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      document.querySelector("dialog[open] .dialog-foot .btn-primary")?.click();
    }
  });
  openDialog({ title: t("ui.labeled.title"), body, initialFocus: "#labeled-path", actions: [{ label: t("ui.labeled.preview"), kind: "primary", onClick: preview }] });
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
 * Open the second dialog: the settings, the table of names and the apply.
 * @param {{id: string, name: string, classes?: Array}} project - the project.
 * @param {Object} state - the source and its settings.
 * @param {Object} first - the first preview.
 * @param {Function} onStarted - called with the queued job after the dialog closed.
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 */
function openPreview(project, state, first, onStarted, tasks) {
  const classes = project.classes ?? [];
  const taskFields = createTaskFields({ projectId: project.id, tasks, idPrefix: "labeled-task" });
  let current = first;
  let serial = 0;
  const options = { conflicts: "keep", unclassified: state.kind === "csv" ? "import" : "skip" };
  const failure = el("p", { class: "field-error", role: "alert" });
  const facts = el("p", { class: "labeled-facts" });
  const summary = el("p", { class: "labeled-summary", role: "status" });
  const settings = el("div", { class: "labeled-settings" });
  const prefix = el("div", { class: "notice-info", hidden: true });
  const missing = el("div");
  const unclassified = el("input", { type: "checkbox", id: "labeled-unclassified" });
  unclassified.checked = options.unclassified === "import";
  const unclassifiedRow = el("label", { class: "check", for: "labeled-unclassified" }, unclassified, el("span"));
  const anomaly = project.type === ANOMALY;
  const normal = anomaly ? classes.find((item) => item.reserved) : null;
  const teachKeys = normal ? new Set([`id:${normal.id}`]) : null;  // the model of the anomaly type learns from Normal images only
  const purpose = createPurposeChooser({ onChange: () => {}, anomaly });
  const table = createMappingTable({ classes, onChange: paintSummary });
  const conflicts = ["keep", "replace"].map((value) => {
    const input = el("input", { type: "radio", name: "labeled-conflicts", id: `labeled-conflicts-${value}`, value });
    input.checked = options.conflicts === value;
    input.addEventListener("change", () => {
      options.conflicts = value;
    });
    return el("label", { class: "check", for: input.id }, input, el("span", { text: t(CONFLICT_TEXT[value]) }));
  });
  unclassified.addEventListener("change", () => {
    options.unclassified = unclassified.checked ? "import" : "skip";
  });
  const body = el(
    "div",
    { class: "form labeled" },
    facts,
    settings,
    prefix,
    table.element,
    summary,
    purpose.element,
    el("fieldset", { class: "labeled-conflicts" }, el("legend", { class: "field-label", text: t("ui.labeled.conflicts.title") }), ...conflicts),
    unclassifiedRow,
    missing,
    taskFields.element,
    failure,
  );

  /**
   * Write the live summary of what the choices will do.
   */
  function paintSummary() {
    const sum = table.summary();
    summary.textContent = t("ui.labeled.summary", {
      count: sum.images,
      images: formatNumber(sum.images),
      labelled: formatNumber(sum.labelled),
      unlabeled: formatNumber(sum.unlabeled),
      ignored: formatNumber(sum.ignored),
    });
    if (sum.unassigned > 0) {
      summary.textContent += ` ${t("ui.labeled.unassigned")}`;
    }
    purpose.hide(sum.labelled === 0);
    purpose.paint(table.classTotals(), Infinity, teachKeys);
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
        paint(true);
      }
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
      failure.textContent = errorText(error);
    }
  }

  /**
   * Draw the settings that depend on the kind of source.
   */
  function paintSettings() {
    settings.replaceChildren();
    if (state.kind === "folder") {
      const levels = current.levels.map((item) => [`${item.anchor}:${item.level}`, levelText(item, item.anchor === current.suggested.anchor && item.level === current.suggested.level)]);
      const level = makeSelect("labeled-level", levels, `${current.anchor}:${current.level}`, (value) => {
        const [anchor, number] = value.split(":");
        state.anchor = anchor;
        state.level = Number(number);
        reload();
      });
      const masks = el("input", { type: "checkbox", id: "labeled-masks2" });
      masks.checked = state.detectMasks;
      masks.addEventListener("change", () => {
        state.detectMasks = masks.checked;
        reload();
      });
      const masksRow2 = offersMasks(project) ? [el("label", { class: "check", for: "labeled-masks2" }, masks, el("span", { text: t("ui.data.folder.masks") }))] : [];
      settings.append(field("labeled-level", t("ui.labeled.level.label"), level), ...masksRow2, ...exportNote(current.export));
      return;
    }
    const columns = current.columns.map((name) => [name, name || t("ui.labeled.csv.unnamed")]);
    const picks = [
      ["file", "ui.labeled.csv.file_column", current.file_column, "fileColumn"],
      ["class", "ui.labeled.csv.class_column", current.class_column, "classColumn"],
    ].map(([key, text, value, prop]) =>
      field(`labeled-${key}-column`, t(text), makeSelect(`labeled-${key}-column`, columns, value, (chosen) => {
        state[prop] = chosen;
        reload();
      })),
    );
    const delimiter = makeSelect("labeled-delimiter", DELIMITERS.map(([value, key]) => [value, t(key)]), state.delimiter ?? "", (value) => {
      state.delimiter = value || null;
      state.fileColumn = null;
      state.classColumn = null;
      reload();
    });
    const note = current.guessed === false ? [el("p", { class: "muted", role: "status", text: t("ui.labeled.csv.not_recognised") })] : [];
    settings.append(...note, ...picks, field("labeled-delimiter", t("ui.labeled.csv.delimiter"), delimiter));
  }

  /**
   * Draw the numbers, the prefix note, the missing files and the table.
   * @param {boolean} [keepSettings=false] - do not rebuild the controls (the one that changed keeps its focus).
   */
  function paint(keepSettings = false) {
    const data = current;
    state.anchor = data.anchor ?? state.anchor;
    state.level = data.level ?? state.level;
    state.fileColumn = data.file_column ?? state.fileColumn;
    state.classColumn = data.class_column ?? state.classColumn;
    if (!keepSettings || state.kind === "csv") {
      const focused = document.activeElement?.id;
      paintSettings();
      if (focused) {
        document.getElementById(focused)?.focus();
      }
    }
    facts.textContent = state.kind === "folder"
      ? t("ui.labeled.facts.folder", { count: data.groups.length, images: formatNumber(data.total_images), masks: formatNumber(data.total_masks), unclassified: formatNumber(data.unclassified), ignored: formatNumber(data.ignored) })
      : t("ui.labeled.facts.csv", { count: data.groups.length, images: formatNumber(data.total_images), rows: formatNumber(data.rows), unclassified: formatNumber(data.unclassified) });
    unclassifiedRow.hidden = data.unclassified === 0;
    unclassifiedRow.lastElementChild.textContent = t(UNCLASSIFIED_TEXT[state.kind], { count: data.unclassified });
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
    missing.replaceChildren(...missingList(data));
    table.setGroups(data.groups);
  }

  /**
   * Send the choices and start the import.
   * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when nothing can be imported or the API refused.
   */
  async function apply() {
    failure.textContent = "";
    const sum = table.summary();
    if (sum.unassigned > 0) {
      failure.textContent = t("ui.labeled.unassigned");
      return false;
    }
    if (sum.labelled + sum.unlabeled + (options.unclassified === "import" ? current.unclassified : 0) === 0) {
      failure.textContent = t("ui.labeled.nothing");
      return false;
    }
    if (!taskFields.validate()) {
      return false;
    }
    const { kind, body } = sourceBody(state);
    try {
      const job = await api(`/api/projects/${project.id}/labeled-import/${kind}`, {
        method: "POST",
        body: { ...body, choices: table.choices(), conflicts: options.conflicts, unclassified: options.unclassified, ...purpose.values(), ...taskFields.values() },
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
      }
      return false;
    }
  }

  const handle = openDialog({
    title: t("ui.labeled.preview_title"),
    body,
    actions: [
      { label: t("ui.labeled.back"), kind: "secondary", onClick: () => window.setTimeout(() => openLabeledImport(project, onStarted, { ...state, stripPrefix: false }, tasks), 0) },
      { label: t("ui.labeled.apply"), kind: "primary", onClick: apply },
    ],
  });
  handle.element.classList.add("dialog-wide");
  paint();
  document.addEventListener("cl:language", () => handle.element.isConnected && (table.refresh(), purpose.refresh()), { once: true });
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
    items.push(el("li", { class: "muted", text: t("ui.labeled.missing_more", { count: data.missing_count - data.missing.length }) }));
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
