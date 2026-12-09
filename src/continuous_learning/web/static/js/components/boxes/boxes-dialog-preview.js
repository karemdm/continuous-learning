/**
 * The second dialog of the import of boxes, polygons and masks: what the preview found, the table of class names, what the boxes are for, the options under Advanced and the apply.
 * @module components/boxes/boxes-dialog-preview
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { createMappingTable } from "../labeled-mapping.js";
import { createPurposeChooser } from "../labeled-purpose.js";
import { createTaskFields } from "../task-fields.js";
import { CONFLICTS, KINDS, ambiguousList, boxesBody, missingList, nothingFound, notes, onlyShapes, requestPreview, shapeNotes, textKey } from "./boxes-dialog-parts.js";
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
  const text = (key, params) => t(textKey(kind, key), params);
  const s = { project, state, onStarted, tasks, kind, text, current: first, serial: 0, options: { conflicts: "keep", allListed: true }, handle: null };
  s.taskFields = createTaskFields({ projectId: project.id, tasks, idPrefix: "boxes-task" });
  s.failure = el("p", { class: "field-error", role: "alert" });
  s.facts = el("p", { class: "labeled-facts" });
  s.summary = el("p", { class: "labeled-summary", role: "status" });
  s.extra = el("div", { class: "boxes-notes" });
  s.prefix = el("div", { class: "notice-info", hidden: true });
  s.missing = el("div");
  s.purpose = createPurposeChooser({ onChange: ignore });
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
  s.handle = openDialog({
    title: s.text("preview_title"),
    body: s.body,
    closeButton: false,
    actions: [
      { label: t("ui.labeled.back"), kind: "secondary", onClick: () => window.setTimeout(() => openSource(s.kind, project, onStarted, { ...state, stripPrefix: false }, tasks), 0) },
      { label: t("ui.labeled.apply"), kind: "primary", onClick: () => apply(s) },
    ],
  });
  s.handle.element.classList.add("dialog-wide");
  s.handle.element.querySelector(".dialog-foot .btn-secondary")?.classList.add("dialog-foot-start");
  paint(s);
  document.addEventListener("cl:language", () => s.handle.element.isConnected && (s.table.refresh(), s.purpose.refresh()), { once: true });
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
  s.purpose.paint(s.table.classTotals(), s.kind === "shapes" ? s.current.with_shapes : s.current.with_boxes);
  if (sum.created.length > 0) {
    s.summary.textContent += ` ${t("ui.labeled.summary_new", { count: sum.created.length, names: sum.created.slice(0, 6).join(", ") + (sum.created.length > 6 ? "…" : "") })}`;
  }
}

/**
 * Read the preview again after a setting changed.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
async function reload(s) {
  s.serial += 1;
  const mine = s.serial;
  s.failure.textContent = "";
  try {
    const data = await requestPreview(s.project.id, s.state);
    if (mine === s.serial) {
      s.current = data;
      paint(s);
    }
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.failure.textContent = errorText(error);
  }
}

/**
 * Write the notes about what the preview found and what the option "list every object" does.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paintNotes(s) {
  s.extra.replaceChildren(...nothingFound(s.current), ...(s.kind === "shapes" ? shapeNotes(s.current) : []), ...notes(s.current, s.options.allListed));
}

/**
 * Draw the numbers, the notes, the prefix note, the missing images and the table.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function paint(s) {
  const data = s.current;
  s.facts.textContent =
    s.kind === "shapes"
      ? t("ui.shapeimport.facts", { images: formatNumber(data.images), withShapes: formatNumber(data.with_shapes), withoutShapes: formatNumber(data.without_shapes), masks: t("ui.shapeimport.count_masks", { count: data.masks }), polygons: t("ui.shapeimport.count_polygons", { count: data.polygons }), count: data.groups.length })
      : t("ui.boximport.facts", { images: formatNumber(data.images), withBoxes: formatNumber(data.with_boxes), withoutBoxes: formatNumber(data.without_boxes), boxes: formatNumber(data.boxes), count: data.groups.length });
  paintNotes(s);
  if (s.polygonsField) {
    s.polygonsField.hidden = !(data.polygons > 0);  // the option is only for a folder that has polygons
  }
  // Nothing would be imported: no image (#331), or only polygons that are left out (#825).
  s.handle.element.querySelector(".dialog-foot .btn-primary").disabled = data.images === 0 || onlyShapes(data);
  for (const part of [s.table.element, s.summary, s.advanced, s.listedField]) {
    part.hidden = data.images === 0;  // nothing to map or to set
  }
  s.prefix.hidden = data.prefix === null;
  if (data.prefix !== null) {
    s.prefix.replaceChildren(
      el("span", { text: t(s.state.stripPrefix ? "ui.labeled.prefix.applied" : "ui.labeled.prefix.found", { prefix: data.prefix }) }),
      el("button", {
        type: "button",
        class: "btn btn-secondary",
        text: t(s.state.stripPrefix ? "ui.labeled.prefix.keep" : "ui.labeled.prefix.strip", { prefix: data.prefix }),
        onclick: () => togglePrefix(s),
      }),
    );
  }
  s.missing.replaceChildren(...ambiguousList(data), ...missingList(data));
  s.table.setGroups(data.groups);
}

/**
 * Strip the common prefix of the image names the preview found, or keep it, and read the preview again.
 * @param {Object} s - the state of the dialog (`createPreviewState`).
 */
function togglePrefix(s) {
  s.state.stripPrefix = !s.state.stripPrefix;
  reload(s);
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
