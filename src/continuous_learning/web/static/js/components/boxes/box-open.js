/**
 * The first steps of the box Label screen: read the scope (tasks, numbers, empty states) and what the review starts from.
 * @module components/boxes/box-open
 */

import { api, errorText } from "../../shell/api.js";
import { sectionHref } from "../../shell/current-project.js";
import { takeRequestedReview } from "../../shell/image-filter.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { formatScope, noWorkKey, parseScope, readOpening, scopeExists, showLabelError } from "../label-scope.js";
import { readScope } from "../label/label-screen.js";
import { placeFromRoute } from "../label-place.js";
import { askedFilter, segmentFilter } from "../review-scope.js";
import { reviewOf, showEmpty } from "./box-data.js";
import { AUTO_KEY, startSegment } from "./box-state.js";

/**
 * Read the tasks, the request of another page, the numbers of the scope and the three buckets of the review, or say why
 * there is nothing to label (no classes, no images, an error).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Promise<boolean>} true when the screen can go on, false when it was replaced by a message, a redirect or
 *   the person left.
 */
export async function openScope(s) {
  try {
    s.tasks = (await api(`/api/projects/${s.project.id}/tasks?type=${encodeURIComponent(s.project.type)}`, { quiet: true })).tasks;
  } catch (error) {
    /* no tasks: the screen works on the whole project */
  }
  if (s.scope === null) {
    const remembered = parseScope(readSetting(s.scopeMemory));
    if (remembered !== null && (await scopeExists(s.project.id, s.project.type, remembered, s.tasks))) {
      window.location.replace(sectionHref("label", remembered.task, remembered.job));
      return false;
    }
  } else {
    writeSetting(s.scopeMemory, formatScope(s.scope));
  }
  if (s.signal.aborted) {
    return false;
  }
  // "Review these in Label" of Data, an Overview count, or the place kept in the address (Back, a reload)
  s.asked = takeRequestedReview(s.project.id) ?? placeFromRoute(window.location.hash);
  s.includeHeld = Boolean(s.asked?.includeReference);
  try {
    if (s.scope) {
      s.scopeInfo = await readScope(s.project.id, s.project.type, s.scope);
    }
    // one request gives the numbers and the review; the placeholder of the page stays until they are in
    const opening = await readOpening(s.base, s.project, s.scope, s.classIds, s.includeHeld);
    s.summary = opening.summary;
    s.counts = reviewOf(opening.review);
  } catch (error) {
    s.q("#label-loading").hidden = true;
    showLabelError(s.root, errorText(error), s.project.id, s.scope !== null);
    return false;
  }
  s.q("#label-loading").hidden = true;
  if (s.signal.aborted) {
    return false;
  }
  if (s.classes.length === 0) {
    showEmpty(s, "ui.label.no_classes", "ui.label.go_project", sectionHref("settings"));
    return false;
  }
  if (s.summary.total_images === 0) {
    showEmpty(s, noWorkKey(s.summary), "ui.label.go_data", sectionHref("data"));
    return false;
  }
  return true;
}

/**
 * Set what the review starts from (the request of another page and the three buckets were read by `openScope`): the
 * order, the filter of the first list, the class and the fill the screen starts with.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function initReview(s) {
  s.order = readSetting(s.orderKey, "default") === "useful" ? "useful" : "default";
  s.filter = s.asked
    ? askedFilter(s, s.asked)
    : segmentFilter(s, startSegment(readSetting(s.segmentKey), s.counts));
  s.loadedModel = s.counts?.model ?? null;
  s.currentId = s.classes[0].id;
  s.fill = Number(readSetting(s.fillKey, s.shaped ? "20" : "0")) || 0;  // a polygon reads by its fill, a box by its outline
  s.autoAdvance = readSetting(AUTO_KEY, "on") !== "off";
}
