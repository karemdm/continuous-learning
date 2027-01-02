/**
 * The shared parts of the import dialogs for boxes, polygons and masks: the formats and the texts of each kind, the request of a preview, and the notes the preview writes about what it found.
 * @module components/boxes/boxes-dialog-parts
 */

import { api } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";

/** The formats of boxes, in the order of the radio buttons; each is read by the server from a file or a folder. */
export const FORMATS = ["coco", "yolo", "cvat", "voc", "labelme"];
/** The formats of polygons and masks: the same, and a folder of mask PNG files. */
export const SHAPE_FORMATS = ["coco", "yolo", "cvat", "labelme", "masks"];
/** The format of the tracks of a video (MOT or CVAT for video): offered with the boxes, read by its own dialogs. */
export const TRACKS = "tracks";
/** The formats read from a folder, which has the images inside (no "Folder of the images"). */
export const FOLDER_FORMATS = new Set(["yolo", "masks"]);
/** The formats with one annotation file per image. */
const FILE_PER_IMAGE = new Set(["voc", "labelme"]);
/** What differs between the import of boxes and the one of polygons and masks. */
export const KINDS = {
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
  "format.voc": "ui.boximport.format.voc",
  "format.labelme": "ui.boximport.format.labelme",
  "path.coco": "ui.boximport.path.coco",
  "path.yolo": "ui.boximport.path.yolo",
  "path.cvat": "ui.boximport.path.cvat",
  "path.voc": "ui.boximport.path.voc",
  "path.labelme": "ui.boximport.path.labelme",
  "placeholder.coco": "ui.boximport.placeholder.coco",
  "placeholder.yolo": "ui.boximport.placeholder.yolo",
  "placeholder.cvat": "ui.boximport.placeholder.cvat",
  "placeholder.voc": "ui.boximport.placeholder.voc",
  "placeholder.labelme": "ui.boximport.placeholder.labelme",
  "source_help.coco": "ui.boximport.source_help.coco",
  "source_help.yolo": "ui.boximport.source_help.yolo",
  "source_help.cvat": "ui.boximport.source_help.cvat",
  "source_help.voc": "ui.boximport.source_help.voc",
  "source_help.labelme": "ui.boximport.source_help.labelme",
  "empty.coco": "ui.boximport.empty.coco",
  "empty.yolo": "ui.boximport.empty.yolo",
  "empty.cvat": "ui.boximport.empty.cvat",
  "empty.voc": "ui.boximport.empty.voc",
  "empty.labelme": "ui.boximport.empty.labelme",
  "nothing_why.coco": "ui.boximport.nothing_why.coco",
  "nothing_why.yolo": "ui.boximport.nothing_why.yolo",
  "nothing_why.cvat": "ui.boximport.nothing_why.cvat",
  "nothing_why.voc": "ui.boximport.nothing_why.voc",
  "nothing_why.labelme": "ui.boximport.nothing_why.labelme",
  "format.tracks": "ui.tracksimport.format",
  "path.tracks": "ui.tracksimport.path",
  "placeholder.tracks": "ui.tracksimport.placeholder",
  "source_help.tracks": "ui.tracksimport.source_help",
  "empty.tracks": "ui.tracksimport.empty",
  "summary": "ui.boximport.summary",
  "refused": "ui.boximport.refused",
  "all_listed": "ui.boximport.all_listed",
  "all_listed.hint": "ui.boximport.all_listed.hint",
  "unmarked": "ui.boximport.unmarked",
  "complete": "ui.boximport.complete",
  "unlisted": "ui.boximport.unlisted",
  "unlisted.coco": "ui.boximport.unlisted.coco",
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
  "source_help.labelme": "ui.shapeimport.source_help.labelme",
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
  "unlisted.coco": "ui.shapeimport.unlisted.coco",
  "no_names": "ui.shapeimport.no_names",
  "conflicts.title": "ui.shapeimport.conflicts.title",
  "conflicts.keep": "ui.shapeimport.conflicts.keep",
  "conflicts.replace": "ui.shapeimport.conflicts.replace",
  "advanced.keep": "ui.shapeimport.advanced.keep",
  "advanced.replace": "ui.shapeimport.advanced.replace",
};
export const CONFLICTS = ["keep", "replace"];
const REASON_TEXT = {
  box_shape: "ui.boximport.reason.box_shape",
  box_invalid: "ui.boximport.reason.box_invalid",
  box_unreadable: "ui.boximport.reason.box_unreadable",
  box_category_unknown: "ui.boximport.reason.box_category_unknown",
  box_image_unlisted: "ui.boximport.reason.box_image_unlisted",
  box_degenerate: "ui.boximport.reason.box_degenerate",
  box_outside: "ui.boximport.reason.box_outside",
  box_track_invalid: "ui.boximport.reason.box_track_invalid",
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
export function textKey(kind, key) {
  return (kind === "shapes" ? SHAPE_TEXT : BOX_TEXT)[key];
}

/**
 * Give the function that words a text of the dialog in the key set of its kind.
 * @param {string} kind - "boxes" or "shapes".
 * @returns {Function} `(key, params) => string`, the translated text of the short key.
 */
export function textOf(kind) {
  return (key, params) => t(textKey(kind, key), params);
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

/** The flags a source can put on a box, by the name the API gives. */
const MARK_TEXT = {
  occluded: "ui.boximport.flag_mark.occluded",
  truncated: "ui.boximport.flag_mark.truncated",
  difficult: "ui.boximport.flag_mark.difficult",
};

/**
 * Write the flags the boxes of a source have, as "2 difficult, 1 truncated".
 * @param {Object<string, number>|undefined} flags - the `flags` of a preview or of the labels of a job result.
 * @returns {string} the flags with their counts, or "" when there is none.
 */
export function flagMarks(flags) {
  return Object.entries(flags ?? {})
    .filter(([mark, count]) => count > 0 && MARK_TEXT[mark])
    .map(([mark, count]) => t(MARK_TEXT[mark], { count }))
    .join(", ");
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
export function boxesBody(state) {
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
export function requestPreview(projectId, state) {
  return api(`/api/projects/${projectId}/labeled-import/${KINDS[state.kind ?? "boxes"].endpoint}/preview`, { method: "POST", body: boxesBody(state), quiet: true });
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
export function missingList(data) {
  if (!data.missing_count) {
    return [];
  }
  const items = data.missing.map((name) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: name || "?" })));
  if (data.missing_count > data.missing.length) {
    items.push(el("li", { class: "muted", text: t("ui.report.more_not_listed", { count: data.missing_count - data.missing.length }) }));
  }
  return [details(t("ui.boximport.missing", { count: data.missing_count }), items)];
}

/**
 * List the images the file names that match more than one file.
 * @param {Object} data - the preview.
 * @returns {HTMLElement[]} nothing, or a note and a closed `<details>` with the names.
 */
export function ambiguousList(data) {
  if (!data.ambiguous_count) {
    return [];
  }
  const items = data.ambiguous.map((name) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: name || "?" })));
  if (data.ambiguous_count > data.ambiguous.length) {
    items.push(el("li", { class: "muted", text: t("ui.report.more_not_listed", { count: data.ambiguous_count - data.ambiguous.length }) }));
  }
  return [
    el("p", { class: "report-note", role: "status", text: t("ui.boximport.ambiguous_note", { count: data.ambiguous_count }) }),
    details(t("ui.boximport.ambiguous_open", { count: data.ambiguous_count }), items),
  ];
}

/**
 * List the label files of a YOLO folder that cannot be read (their images are imported with no box).
 * @param {Object} data - the preview.
 * @returns {HTMLElement[]} nothing, or a note and a closed `<details>` with the file names.
 */
export function unreadableList(data) {
  if (!data.unreadable_count) {
    return [];
  }
  const files = FILE_PER_IMAGE.has(data.format);  // VOC and LabelMe: any file of the folder; YOLO: a label file
  const items = data.unreadable.map((name) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: name })));
  if (data.unreadable_count > data.unreadable.length) {
    items.push(el("li", { class: "muted", text: t("ui.report.more_not_listed", { count: data.unreadable_count - data.unreadable.length }) }));
  }
  return [
    el("p", { class: "report-note", role: "status", text: t(files ? "ui.boximport.unreadable_files_note" : "ui.boximport.unreadable_note", { count: data.unreadable_count }) }),
    details(t(files ? "ui.boximport.unreadable_files_open" : "ui.boximport.unreadable_open", { count: data.unreadable_count }), items),
  ];
}

/**
 * Say why nothing would be imported, with what was looked for (so the person knows what to change).
 * @param {Object} data - the preview.
 * @returns {HTMLElement[]} nothing when at least one image was found, else the reason (and the label files that have no image).
 */
export function nothingFound(data) {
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
export function notes(data, listed) {
  const kind = kindOf(data);
  const text = textOf(kind);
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
    found.push(el("p", { class: "muted", role: "status", text: text(data.format === "coco" ? "unlisted.coco" : "unlisted", { count: data.unlisted }) }));
  }
  if (data.background > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.background", { count: data.background }) }));
  }
  if (data.unlabeled > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.unlabeled", { count: data.unlabeled }) }));
  }
  const marks = flagMarks(data.flags);
  if (marks !== "") {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.boximport.flagged", { marks }) }));
  }
  if (data.clipped > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t(kind === "shapes" ? "ui.shapeimport.clipped" : "ui.boximport.clipped", { count: data.clipped }) }));
  }
  if (data.specks > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.shapeimport.specks", { count: data.specks }) }));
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
export function shapeNotes(data) {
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
export function onlyShapes(data) {
  return data.boxes === 0 && data.complete === 0 && (data.refused?.box_shape ?? 0) > 0;
}

/**
 * Read the first preview of a source. A YOLO folder with only polygons would be read as images with no object, so it
 * is read again with the polygons turned into their boxes (the person can still untick it).
 * @param {string} projectId - the project.
 * @param {Object} state - the source and its settings.
 * @returns {Promise<{state: Object, data: Object}>} the settings the preview was read with and the preview.
 * @throws {ApiError} when the server refuses the source.
 */
export async function readFirstPreview(projectId, state) {
  const data = await requestPreview(projectId, state);
  if (state.format === "yolo" && !state.polygonsAsBoxes && state.kind !== "shapes" && onlyShapes(data)) {
    const converted = { ...state, polygonsAsBoxes: true };
    return { state: converted, data: await requestPreview(projectId, converted) };
  }
  return { state, data };
}
