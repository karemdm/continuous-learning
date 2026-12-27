/**
 * The second dialog of the import of boxes, polygons and masks: what the preview found, the table of class names, what the boxes are for, the options under Advanced and the apply.
 * @module components/boxes/boxes-dialog-preview
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { newClassesText, paintPrefix, reloadPreview } from "../import-preview.js";
import { createMappingTable } from "../labeled-mapping.js";
import { KEEP_TO_MEASURE, createPurposeChooser } from "../labeled-purpose.js";
import { createTaskFields } from "../task-fields.js";
import { CONFLICTS, KINDS, ambiguousList, boxesBody, missingList, nothingFound, notes, onlyShapes, requestPreview, shapeNotes, unreadableList, textOf } from "./boxes-dialog-parts.js";
import { openSource } from "./boxes-dialog-source.js";

/** Do nothing (the purpose chooser needs a callback, and the summary reads its values when it paints). */
function ignore() {}

/**
 * Make the state of the second dialog: what it was given, the options the person chooses and the widgets of the form.
 * @param {{id: string, name: string, classes?: Array}} project - the project.
 * @param {Object} state - the source and its settings.
 * @param {Object} first - the first preview.
 * @param {Function} onStarted - called with the queued job after the dialog closed.
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 * @returns {Object} the state.
 */
function createPreviewState(project, state, first, onStarted, tasks) {
  const kind = state.kind ?? "boxes";
  const text = textOf(kind);
  const s = { project, state, onStarted, tasks, kind, text, current: first, serial: 0, options: { conflicts: "keep", allListed: true }, handle: null };
  s.taskFields = createTaskFields({ projectId: project.id, tasks, idPrefix: "boxes-task" });
  s.failure = el("p", { class: "field-error", role: "alert" });
  s.facts = el("p", { class: "labeled-facts" });
  s.summary = el("p", { class: "labeled-summary", role: "status" });
  s.extra = el("div", { class: "boxes-notes" });
  s.prefix = el("div", { class: "notice-info", hidden: true });
  s.missing = el("div");
  s.purpose = createPurposeChooser({ onChange: ignore, keep: KEEP_TO_MEASURE });
  s.table = createMappingTable({ classes: project.classes ?? [], onChange: () => paintSummary(s), boxes: true, unit: KINDS[kind].unit });
  buildOptions(s);
  s.body = el(
    "div",
    { class: "form labeled" },
    s.facts,
    s.extra,
    s.prefix,
    s.table.element,
    s.summary,
    s.listedField,
    s.polygonsField,
    s.purpose.element,
    s.missing,
    s.advanced,
    s.failure,
  );
  return s;
}

/**
 * Build the options of the second dialog: what to do with an image that already has boxes, the YOLO polygons read as
 * boxes, "the files list every object" and the closed "Advanced" section.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function buildOptions(s) {
  const conflicts = CONFLICTS.map((value) => {
    const input = el("input", { type: "radio", name: "boxes-conflicts", id: `boxes-conflicts-${value}`, value });
    input.checked = s.options.conflicts === value;
    input.addEventListener("change", () => {
      s.options.conflicts = value;
    });
    return el("label", { class: "check", for: input.id }, input, el("span", { text: s.text(`conflicts.${value}`) }));
  });
  const polygons = el("input", { type: "checkbox", id: "boxes-polygons", "aria-describedby": "boxes-polygons-hint" });
  polygons.checked = Boolean(s.state.polygonsAsBoxes);
  polygons.addEventListener("change", () => {
    s.state.polygonsAsBoxes = polygons.checked;
    reload(s);
  });
  s.polygonsField =
    s.kind === "boxes" && s.state.format === "yolo"
      ? el(
          "div",
          { class: "labeled-listed" },
          el("label", { class: "check", for: polygons.id }, polygons, el("span", { text: t("ui.boximport.polygons") })),
          el("p", { class: "muted", id: "boxes-polygons-hint", text: t("ui.boximport.polygons.hint") }),
        )
      : null;
  const listed = el("input", { type: "checkbox", id: "boxes-all-listed", "aria-describedby": "boxes-all-listed-hint" });
  listed.checked = s.options.allListed;
  listed.addEventListener("change", () => {
    s.options.allListed = listed.checked;
    paintNotes(s);
  });
  s.listedField = el(
    "div",
    { class: "labeled-listed" },
    el("label", { class: "check", for: listed.id }, listed, el("span", { text: s.text("all_listed") })),
    el("p", { class: "muted", id: "boxes-all-listed-hint", text: s.text("all_listed.hint") }),
  );
  s.advancedSummary = el("summary", {});
  s.advanced = el(
    "details",
    { class: "advanced" },
    s.advancedSummary,
    el("fieldset", { class: "labeled-conflicts" }, el("legend", { class: "field-label", text: s.text("conflicts.title") }), ...conflicts),
    s.taskFields.element,
  );
}

/**
 * Open the second dialog: the table of names, what the boxes are for and the apply.
 * @param {{id: string, name: string, classes?: Array}} project - the project.
 * @param {Object} state - the source and its settings.
 * @param {Object} first - the first preview.
 * @param {Function} onStarted - called with the queued job after the dialog closed.
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 */
export function openPreview(project, state, first, onStarted, tasks) {
  const s = createPreviewState(project, state, first, onStarted, tasks);
  paintAdvanced(s);
  s.advanced.addEventListener("input", () => paintAdvanced(s));
  s.advanced.addEventListener("change", () => paintAdvanced(s));
  const closed = new AbortController();  // the language is followed while the dialog is open
  s.handle = openDialog({
    onClose: () => closed.abort(),
    title: s.text("preview_title"),
    body: s.body,
    closeButton: false,
    actions: [
      { label: t("ui.labeled.back"), kind: "secondary", start: true, onClick: () => window.setTimeout(() => openSource(s.kind, project, onStarted, { ...state, stripPrefix: false }, tasks), 0) },
      { label: t("ui.labeled.apply"), kind: "primary", onClick: () => apply(s) },
    ],
  });
  s.handle.element.classList.add("dialog-wide");
  paint(s);
  document.addEventListener("cl:language", () => (s.table.refresh(), s.purpose.refresh()), { signal: closed.signal });
}

/**
 * Write the summary line of the closed "Advanced" options with the values they have now.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paintAdvanced(s) {
  const { task_name: name, job_size: size } = s.taskFields.values();
  s.advancedSummary.textContent = t("ui.boximport.advanced", {
    task: name ?? t("ui.boximport.advanced.task_new"),
    jobs: size === null ? t("ui.boximport.advanced.one_job") : t("ui.boximport.advanced.job_size", { size }),
    conflicts: s.text(s.options.conflicts === "keep" ? "advanced.keep" : "advanced.replace"),
  });
}

/**
 * Write the live summary of what the choices will do.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paintSummary(s) {
  const sum = s.table.summary();
  s.summary.textContent = s.text("summary", { labelled: formatNumber(sum.labelled), ignored: formatNumber(sum.ignored) });
  s.purpose.hide(sum.labelled === 0);
  const split = s.table.classSets(s.current.sets ?? []);  // an image teaches for every class it shows, as the apply
  s.purpose.paint(split.totals, Infinity, null, split.sets);
  s.summary.textContent += newClassesText(sum.created);
}

/**
 * Read the preview again after a setting changed.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 * @returns {Promise<void>} resolves when the preview is shown or the refusal is written.
 */
function reload(s) {
  return reloadPreview(s, requestPreview, paint);
}

/**
 * Write the notes about what the preview found and what the option "list every object" does.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paintNotes(s) {
  s.extra.replaceChildren(...nothingFound(s.current), ...(s.kind === "shapes" ? shapeNotes(s.current) : []), ...notes(s.current, s.options.allListed));
}

/**
 * Say what a source of boxes holds: the images found and their boxes by class name, then the images with no box
 * when there are some.
 * @param {Object} data - the preview.
 * @returns {string} the line.
 */
function boxFacts(data) {
  const line = t("ui.boximport.facts", { count: data.groups.length, images: data.images, boxes: data.boxes });
  return data.without_boxes > 0 ? `${line} ${t("ui.boximport.facts_without", { count: data.without_boxes })}` : line;
}

/**
 * Say what a source of shapes holds: the images found and their masks and polygons (those there are) by class name,
 * then the images with no shape when there are some.
 * @param {Object} data - the preview.
 * @returns {string} the line.
 */
function shapeFacts(data) {
  const masks = t("ui.shapeimport.count_masks", { count: data.masks });
  const polygons = t("ui.shapeimport.count_polygons", { count: data.polygons });
  const both = t("ui.shapeimport.count_both", { masks, polygons });
  const shapes = data.masks > 0 && data.polygons > 0 ? both : data.masks > 0 ? masks : polygons;
  const line = t("ui.shapeimport.facts", { count: data.groups.length, images: data.images, shapes });
  return data.without_shapes > 0 ? `${line} ${t("ui.shapeimport.facts_without", { count: data.without_shapes })}` : line;
}

/**
 * Draw the numbers, the notes, the prefix note, the missing images and the table.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paint(s) {
  const data = s.current;
  s.facts.textContent = s.kind === "shapes" ? shapeFacts(data) : boxFacts(data);
  paintNotes(s);
  if (s.polygonsField) {
    s.polygonsField.hidden = !(data.polygons > 0);  // the option is only for a folder that has polygons
  }
  // Nothing would be imported: no image, or only polygons that are left out.
  s.handle.element.querySelector(".dialog-foot .btn-primary").disabled = data.images === 0 || onlyShapes(data);
  for (const part of [s.table.element, s.summary, s.advanced, s.listedField]) {
    part.hidden = data.images === 0;  // nothing to map or to set
  }
  paintPrefix(s, reload);
  s.missing.replaceChildren(...unreadableList(data), ...ambiguousList(data), ...missingList(data));
  s.table.setGroups(data.groups);
}

/**
 * Send the choices and start the import.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when nothing can be imported or the API refused.
 */
async function apply(s) {
  s.failure.textContent = "";
  if (s.current.images === 0 || onlyShapes(s.current)) {
    s.failure.textContent = t("ui.boximport.nothing");
    return false;
  }
  if (!s.taskFields.validate()) {
    s.advanced.open = true;  // the wrong field is inside
    return false;
  }
  const applyButton = s.handle.element.querySelector(".dialog-foot .btn-primary");
  const applyLabel = applyButton.textContent;
  applyButton.textContent = t("ui.labeled.starting");  // the button is out of use while the source is read
  try {
    const job = await api(`/api/projects/${s.project.id}/labeled-import/${KINDS[s.kind].endpoint}`, {
      method: "POST",
      body: { ...boxesBody(s.state), choices: s.table.choices(), conflicts: s.options.conflicts, all_listed: s.options.allListed, ...s.purpose.values(), ...s.taskFields.values() },
      quiet: true,
    });
    s.taskFields.remember();
    window.setTimeout(() => s.onStarted(job), 0);
    return undefined;
  } catch (error) {
    applyButton.textContent = applyLabel;
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (!s.taskFields.showError(error, errorText(error))) {
      s.failure.textContent = errorText(error);
    } else {
      s.advanced.open = true;
    }
    return false;
  }
}
