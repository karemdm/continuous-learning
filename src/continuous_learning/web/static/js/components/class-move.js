/**
 * Give every image of one class another class, without loading the whole list into the grid: the ids are read
 * from `GET /images?class_id=` page by page and sent to `POST /labels/bulk` in chunks. Used to empty a class
 * before deleting it ("Label 952 images of this class as..."). In a type of objects the boxes or shapes of the
 * class take the other class instead (`POST /labels/move`): "Move 3 boxes to...".
 * @module components/class-move
 */

import { api, report } from "../shell/api.js";
import { t } from "../shell/i18n.js";
import { pushRecent } from "../shell/recent-classes.js";
import { showToast } from "../shell/toast.js";
import { BOX_TYPES, CLASSIFICATION, SHAPE_TYPES, typePath } from "../shell/types.js";
import { openClassDialog } from "./class-dialog.js";

const PAGE = 500;  // the most images the list gives per call
const CHUNK = 10_000;  // the most images the bulk label takes per call

/**
 * Give the suffix of the words of a type of objects: what moves is its boxes or its shapes, not images.
 * @param {string} type - the annotation type.
 * @returns {string} `_boxes`, `_shapes`, or "" for a type whose label is the class of the image.
 */
export function objectNoun(type) {
  return BOX_TYPES.has(type) ? "_boxes" : SHAPE_TYPES.has(type) ? "_shapes" : "";
}

/**
 * Read the ids of every image that has a class.
 * @param {string} projectId - the project.
 * @param {string} classId - the class.
 * @param {string} [type] - the annotation type of the class.
 * @returns {Promise<string[]>} the ids, in import order.
 */
async function imageIdsOfClass(projectId, classId, type = CLASSIFICATION) {
  const ids = [];
  let total = Infinity;
  while (ids.length < total) {
    const page = await api(`/api/projects/${projectId}/images?state=all&class_id=${encodeURIComponent(classId)}&type=${encodeURIComponent(type)}&offset=${ids.length}&limit=${PAGE}`, { quiet: true });
    total = page.total;
    if (page.items.length === 0) {
      break;
    }
    ids.push(...page.items.map((image) => image.id));
  }
  return ids;
}

/**
 * Label with another class every image that has this one.
 * @param {string} projectId - the project.
 * @param {string} fromId - the class to empty.
 * @param {string} toId - the class to give instead.
 * @param {string} [type] - the annotation type of both classes.
 * @returns {Promise<{updated: number, failed: number, objects: number}>} how many images changed, how many could not
 *   and, in a type of objects, how many boxes or shapes took the other class.
 */
async function moveClassImages(projectId, fromId, toId, type = CLASSIFICATION) {
  const ids = await imageIdsOfClass(projectId, fromId, type);
  const objects = objectNoun(type) !== "";
  const route = `${typePath(projectId, type)}/labels/${objects ? "move" : "bulk"}`;
  const moved = { updated: 0, failed: 0, objects: 0 };
  for (let at = 0; at < ids.length; at += CHUNK) {
    const body = { image_ids: ids.slice(at, at + CHUNK), class_id: toId, ...(objects ? { from_class_id: fromId } : {}) };
    const answer = await api(route, { method: "POST", body, quiet: true });
    moved.updated += answer.updated.length;
    moved.failed += answer.failed.length;
    moved.objects += answer.objects ?? 0;
  }
  return moved;
}

/**
 * Move the images to the class chosen and say what happened.
 * @param {Object} s - what is moved: `projectId`, `type`, `from` and `onDone`.
 * @param {{id: string, name: string}} target - the class chosen.
 * @returns {Promise<void>} resolves when the move is done and reported.
 */
async function moveToClass(s, target) {
  pushRecent(s.projectId, target.id);
  try {
    const { updated, failed, objects } = await moveClassImages(s.projectId, s.from.id, target.id, s.type);
    const noun = objectNoun(s.type);
    if (updated > 0) {
      const count = noun ? objects : updated;
      showToast(t(noun ? `ui.class.moved${noun}` : "ui.batch.done", { count, name: target.name }), { kind: "ok" });
    }
    if (failed > 0) {
      showToast(t("ui.batch.failed_title", { count: failed }), { kind: "error" });
    }
  } catch (error) {
    report(error);
  }
  s.onDone();
}

/**
 * Ask for the class to give and move the images of a class to it.
 * @param {Object} options - what to move.
 * @param {string} options.projectId - the project.
 * @param {string} [options.type] - the annotation type of the classes.
 * @param {{id: string, name: string}} options.from - the class to empty.
 * @param {number} options.count - how many images (in a type of objects, boxes or shapes) have it (for the texts).
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {Object<string, number>} options.counts - images (in a type of objects, boxes or shapes) per class id.
 * @param {Function} options.onDone - called after the move (even a partial one), to ask about the delete again.
 */
export function chooseClassToMoveTo({ projectId, type = CLASSIFICATION, from, count, classes, counts, onDone }) {
  const others = classes.filter((item) => item.id !== from.id);
  const noun = objectNoun(type);
  openClassDialog({
    projectId,
    title: t(`ui.class.move_title${noun}`, { count, name: from.name }),
    classes: others,
    counts,
    describe: (item) => t(noun ? "ui.class.move_to" : "ui.class.move_as", { name: item.name }),
    onPick: (target) => moveToClass({ projectId, type, from, onDone }, target),
  });
}
