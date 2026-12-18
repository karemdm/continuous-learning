/**
 * Keeping a candidate of click-to-segment as polygons, one per separate part.
 * @module components/shapes/sam-keep
 */

import { errorText } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { idsFrom, polygonsOf } from "./sam-helpers.js";
import { clearPrompts } from "./sam-job.js";
import { paint, paintOptions } from "./sam-paint.js";

/**
 * Keep the current candidate as polygons of the person, one per separate part, as an accepted suggestion; the
 * tool stays for the next object.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when its polygons are being traced.
 */
export function accept(s) {
  const item = s.candidates[s.chosen];
  const classId = s.host.currentClass()?.id ?? null;
  if (!item?.bits || classId === null || s.tracing) {
    if (classId === null && item) {
      s.host.say("ui.sam.no_class", {});
    }
    return false;
  }
  keepAsPolygon(s, item, classId);
  return true;
}

/**
 * Keep a candidate as polygons: the server traces its outline (one per part of the mask, specks left out), the
 * polygons are simplified with the default tolerance and added as new objects of the person, the first one
 * selected. The candidate stays if it fails.
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the candidate.
 * @param {string} classId - the class of the new polygons.
 * @returns {Promise<void>} resolves when they are kept or the failure is said.
 */
async function keepAsPolygon(s, item, classId) {
  const target = s.imageId;
  const mine = s.asked;
  s.tracing = true;
  paintOptions(s);
  let answer;
  try {
    answer = await s.service.outline({ image_id: target, png: item.png });
  } catch (error) {
    s.tracing = false;
    if (s.imageId === target) {
      s.failure = `${t("ui.sam.outline_failed")}${error?.code ? ` ${errorText(error)}` : ""}`;
      paint(s);
    }
    return;
  }
  s.tracing = false;
  if (s.imageId !== target || mine !== s.asked) {
    paint(s);
    return;
  }
  const traced = answer.polygons ?? [];
  if (traced.length === 0) {
    s.failure = t("ui.sam.outline_failed");
    paint(s);
    return;
  }
  const made = polygonsOf(traced, s.host.imageSize(), classId, idsFrom(s.host.newId(), traced.length));
  const list = [...s.host.shapes(), ...made];
  clearPrompts(s);
  s.host.commit(list, "polygon", made[0].id);
  s.host.say("ui.sam.accepted_polygon", { count: made.length });
}
