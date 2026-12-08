/**
 * Keeping a candidate of click-to-segment as a mask or as a polygon.
 * @module components/shapes/sam-keep
 */

import { errorText } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { bitsExtent } from "./mask-pixels.js";
import { idsFrom, polygonsOf } from "./sam-helpers.js";
import { clearPrompts } from "./sam-job.js";
import { paint, paintOptions } from "./sam-paint.js";

/**
 * Keep the current candidate as a mask or a polygon of the person (the setting "Keep as"); the tool stays for the
 * next object.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when it was kept, or its polygon is being traced.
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
  if (s.keep === "polygon") {
    keepAsPolygon(s, item, classId);
    return true;
  }
  const made = { id: s.host.newId(), kind: "mask", class_id: classId, source: "human", bits: item.bits, ...bitsExtent(item.bits) };
  const list = [...s.host.shapes(), made];
  const select = made.id;
  clearPrompts(s);
  s.host.commit(list, "mask", select);
  s.host.say("ui.sam.accepted", {});
  return true;
}

/**
 * Keep a candidate as polygons: the server traces its outline, the polygons are simplified with the default
 * tolerance (one per part of the mask) and added as new objects of the person. The candidate stays if it fails.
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
  s.host.say("ui.sam.accepted_polygon", {});
}
