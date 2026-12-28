/**
 * The annotation types of a project (*Type* in the interface, *Tipo* in Portuguese): the routes of one type, the
 * type the person works on, and the project as the pages need it (its types with their classes).
 *
 * A project has one or more types. Classes and labels belong to a type, so every call that reads or writes them
 * uses `/api/projects/{id}/types/{type}/...`. The project response lists only the ids of the types; the classes
 * come from the type route (`GET /api/projects/{id}/types`). The switcher of the project bar shows only when a
 * project has two or more types.
 * @module shell/types
 */

import { shownClass } from "../components/class-chip.js";
import { api } from "./api.js";
import { readSetting, writeSetting } from "./store.js";

/** The annotation type a project has first when nothing else is said. */
export const CLASSIFICATION = "classification";
/** The anomaly type: Normal images and defect images; the model suggests a side and a score map. */
export const ANOMALY = "anomaly";
/** The box detection type: one box and class for each object. */
export const DETECTION = "detection";
/** The segmentation type: one polygon or mask for each object. */
export const SEGMENTATION = "segmentation";
/*
 * The traits of each annotation type, as `GET /api/types` gives them (`label`, `masks`, `trains`); a test keeps
 * these sets equal to the table of the server. Every module asks them here rather than naming a type.
 */
/** Every annotation type the application knows, in display order. */
export const KNOWN_TYPES = [CLASSIFICATION, DETECTION, SEGMENTATION, ANOMALY];
/** The annotation types whose label is a set of boxes (`label: "boxes"`): the box editor and the filters of boxes. */
export const BOX_TYPES = new Set([DETECTION]);
/** The annotation types whose label is a set of polygons and masks, one object each (`label: "shapes"`). */
export const SHAPE_TYPES = new Set([SEGMENTATION]);
/** The annotation types that work with segmentation masks (`masks: true`). */
export const MASK_TYPES = new Set([SEGMENTATION, ANOMALY]);
/** The annotation types whose model learns from the labelled examples (`trains: "learn"`); the others train. */
export const LEARN_TYPES = new Set([CLASSIFICATION, ANOMALY]);

/**
 * Tell whether the label of an annotation type is a set of objects (boxes, or polygons and masks).
 * @param {string} type - the annotation type id.
 * @returns {boolean} true for a type of boxes or of polygons and masks.
 */
export function isObjectType(type) {
  return BOX_TYPES.has(type) || SHAPE_TYPES.has(type);
}

/**
 * Give the text of the import of labelled images for an annotation type.
 * @param {string} type - the annotation type id.
 * @returns {string} the key: images with boxes, with polygons or masks, or a labeled dataset.
 */
export function labeledImportKey(type) {
  return BOX_TYPES.has(type) ? "ui.boximport.entry" : SHAPE_TYPES.has(type) ? "ui.shapeimport.entry" : "ui.labeled.entry";
}

/**
 * Tell whether the project has a type that works with segmentation masks (polygons and masks, or the defect masks of anomaly).
 * A project of classes or boxes alone has none, so it is not asked about masks.
 * @param {{type: string, typeList?: Array<{id: string}>}} project - the project, with its `typeList` when it has one.
 * @returns {boolean} true when any type of the project is a shape type or the anomaly type.
 */
export function offersMasks(project) {
  const ids = project.typeList?.length ? project.typeList.map((item) => item.id) : [project.type];
  return ids.some((id) => MASK_TYPES.has(id));
}

const STORAGE_PREFIX = "type_";
/** The read of the types of each project still waiting for its answer, by project id. */
const typeReads = new Map();

/**
 * Give the base of the routes of one annotation type of a project.
 * @param {string} projectId - the project id.
 * @param {string} [type] - the annotation type id.
 * @returns {string} for example "/api/projects/p0001/types/classification".
 */
export function typePath(projectId, type = CLASSIFICATION) {
  return `/api/projects/${projectId}/types/${encodeURIComponent(type)}`;
}

/**
 * Read the types of a project with their classes and how many images are labeled in each. The top bar and the page
 * that open together share one request while it is waiting for its answer.
 * @param {string} projectId - the project id.
 * @returns {Promise<Array<{id: string, available: boolean, classes: Object[], labeled: number}>>} the types; do not
 *   change them, other readers share them.
 */
export function loadTypes(projectId) {
  let read = typeReads.get(projectId);
  if (read === undefined) {
    read = api(`/api/projects/${projectId}/types`, { quiet: true }).then((listed) =>
      listed.types.map((type) => (type.classes ? { ...type, classes: type.classes.map(shownClass) } : type)),
    );
    typeReads.set(projectId, read);
    read.finally(() => typeReads.delete(projectId)).catch(() => undefined);
  }
  return read;
}

/**
 * Read the catalogue of annotation types the application knows; each can be added to a project.
 * @returns {Promise<Array<{id: string}>>} every kind, in the order to show them.
 */
export function loadCatalogue() {
  return api("/api/types", { quiet: true }).then((listed) => listed.types);
}

/**
 * Pick the type the person works on: the last one chosen in this browser for the project when it still exists,
 * else the first type of the project.
 * @param {string} projectId - the project id.
 * @param {Array<{id: string}>} types - the types of the project.
 * @returns {string} the type id (`classification` when the list is empty).
 */
export function chosenType(projectId, types) {
  const saved = readSetting(STORAGE_PREFIX + projectId, "");
  const found = types.find((item) => item.id === saved) ?? types[0];
  return found ? found.id : CLASSIFICATION;
}

/**
 * Remember the type the person works on in this project.
 * @param {string} projectId - the project id.
 * @param {string} type - the type id.
 */
export function chooseType(projectId, type) {
  writeSetting(STORAGE_PREFIX + projectId, type);
}

/**
 * Give a project the data of its types: `typeList` (each type with its classes), `type` (the id of the type the
 * person works on) and `classes` (the classes of that type).
 * @param {Object} project - the project as the API gave it.
 * @returns {Promise<Object>} a copy of the project with `typeList`, `type` and `classes`; a project whose types
 *   cannot be read gets an empty list, so a list of projects still draws.
 */
export async function withTypes(project) {
  let typeList = [];
  try {
    typeList = await loadTypes(project.id);
  } catch (error) {
    /* the page shows the project without its classes; the next visit reads them again */
  }
  const type = chosenType(project.id, typeList);
  return { ...project, typeList, type, classes: typeList.find((item) => item.id === type)?.classes ?? [] };
}
