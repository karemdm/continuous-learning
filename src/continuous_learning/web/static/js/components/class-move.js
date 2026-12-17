/**
 * Give every image of one class another class, without loading the whole list into the grid: the ids are read
 * from `GET /images?class_id=` page by page and sent to `POST /labels/bulk` in chunks. Used to empty a class
 * before deleting it ("Label 952 images of this class as...").
 * @module components/class-move
 */

import { api, report } from "../shell/api.js";
import { t } from "../shell/i18n.js";
import { pushRecent } from "../shell/recent-classes.js";
import { showToast } from "../shell/toast.js";
import { CLASSIFICATION, typePath } from "../shell/types.js";
import { openClassDialog } from "./class-dialog.js";

const PAGE = 500;  // the most images the list gives per call
const CHUNK = 10_000;  // the most images the bulk label takes per call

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
 * @returns {Promise<{updated: number, failed: number}>} how many images changed and how many could not.
 */
async function moveClassImages(projectId, fromId, toId, type = CLASSIFICATION) {
  const ids = await imageIdsOfClass(projectId, fromId, type);
  let updated = 0;
  let failed = 0;
  for (let at = 0; at < ids.length; at += CHUNK) {
    const answer = await api(`${typePath(projectId, type)}/labels/bulk`, { method: "POST", body: { image_ids: ids.slice(at, at + CHUNK), class_id: toId }, quiet: true });
    updated += answer.updated.length;
    failed += answer.failed.length;
  }
  return { updated, failed };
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
    const { updated, failed } = await moveClassImages(s.projectId, s.from.id, target.id, s.type);
    if (updated > 0) {
      showToast(t("ui.batch.done", { count: updated, name: target.name }), { kind: "ok" });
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
 * @param {number} options.count - how many images have it (for the texts).
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {Object<string, number>} options.counts - images per class id.
 * @param {Function} options.onDone - called after the move (even a partial one), to ask about the delete again.
 */
export function chooseClassToMoveTo({ projectId, type = CLASSIFICATION, from, count, classes, counts, onDone }) {
  const others = classes.filter((item) => item.id !== from.id);

  openClassDialog({
    projectId,
    title: t("ui.class.move_title", { count, name: from.name }),
    classes: others,
    counts,
    describe: (item) => t("ui.class.move_as", { name: item.name }),
    onPick: (target) => moveToClass({ projectId, type, from, onDone }, target),
  });
}
