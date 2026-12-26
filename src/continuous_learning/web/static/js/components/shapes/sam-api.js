/**
 * The methods of click-to-segment.
 * @module components/shapes/sam-api
 */

import { t } from "../../shell/i18n.js";
import { isWide, stepCandidate } from "./sam-helpers.js";
import { clearPrompts, decode, discard, dropStale, prepare } from "./sam-job.js";
import { accept } from "./sam-keep.js";
import { active, choose, paint, paintEngines } from "./sam-paint.js";

/**
 * The methods of click-to-segment that give its state: the strip, the tool, the image and the HUD.
 * @param {Object} s - the state of the tool.
 * @returns {Object} the methods.
 */
export function samStateApi(s) {
  return {
    options: s.options,
    active: () => active(s),
    /**
     * Tell whether the tool holds prompts (a digit then changes the class of the next mask, not a shape).
     * @returns {boolean} true with a prompt.
     */
    busy: () => active(s) && (s.points.length > 0 || s.box !== null),
    /**
     * Tell whether a mask waits to be kept (Enter then keeps it).
     * @returns {boolean} true with a candidate.
     */
    hasCandidates: () => active(s) && s.candidates.length > 0,
    /**
     * Give the tool.
     * @param {string} next - the tool of the editor.
     */
    setTool(next) {
      const was = active(s);
      s.tool = next;
      if (was && !active(s)) {
        s.gesture = null;
      }
      if (active(s) && s.status !== "ready" && s.status !== "preparing") {
        prepare(s, false);
      }
      paint(s);
    },
    /**
     * Give the image on screen and the next one; the prompts of the last image go, and so does its encoder
     * unless it also encodes the new image.
     * @param {string|null} id - the image.
     * @param {string|null} next - the next image of the queue, or null.
     */
    setImage(id, next) {
      if (id === s.imageId && next === s.nextId) {
        return;
      }
      const left = s.job;
      s.imageId = id;
      s.nextId = next;
      s.job = null;
      dropStale(s, left);
      window.clearTimeout(s.pollTimer);
      s.status = id !== null && s.ready.has(id) ? "ready" : "idle";
      s.failure = null;
      clearPrompts(s);
      if (active(s)) {
        prepare(s, false);
      }
    },
    /**
     * Give the sentence of the HUD while the tool is active: a slow mask or one that covers almost the whole image
     * (a message), else what the keys do.
     * @returns {{key: string, params: Object, count: string, message: boolean}} the sentence, the points and the box
     *   given, and whether the sentence is a message.
     */
    hud() {
      const parts = s.points.length > 0 ? [t("ui.sam.prompts.points", { count: s.points.length })] : [];
      if (s.box) {
        parts.push(t("ui.sam.prompts.box"));
      }
      const wide = s.candidates.length > 0 && isWide(s.candidates[s.chosen].area);
      let key = s.candidates.length > 0 ? "ui.sam.hud.candidates" : "ui.sam.hud.start";
      if (s.slow) {
        key = s.decoded ? "ui.sam.decoding" : "ui.sam.decoding_first";
      } else if (wide) {
        key = "ui.sam.wide";
      }
      return { key, params: { name: s.host.currentClass()?.name ?? "" }, count: parts.join(", "), message: s.slow || wide };
    }
  };
}

/**
 * The methods of click-to-segment that act: accepting, discarding, removing a prompt, walking the candidates, stopping.
 * @param {Object} s - the state of the tool.
 * @returns {Object} the methods.
 */
export function samActApi(s) {
  return {
    accept: () => accept(s),
    discard: () => discard(s),
    /**
     * Remove the last prompt (Backspace): the last point, or the box when there is no point.
     * @returns {boolean} true when one was removed.
     */
    removeLast() {
      if (s.points.length > 0) {
        s.points = s.points.slice(0, -1);
      } else if (s.box !== null) {
        s.box = null;
      } else {
        return false;
      }
      paint(s);
      decode(s);
      return true;
    },
    /**
     * Move to the previous or next candidate (`,` and `.`).
     * @param {number} step - -1 or 1.
     * @returns {boolean} true when there were candidates to walk.
     */
    walk(step) {
      if (s.candidates.length < 2) {
        return false;
      }
      choose(s, stepCandidate(s.chosen, step, s.candidates.length));
      return true;
    },
    /**
     * Stop a box being drawn, then drop the prompts (Esc).
     * @returns {boolean} true when there was something to stop.
     */
    escape() {
      if (!active(s)) {
        return false;
      }
      return discard(s);
    },
    cancel() {
      s.gesture = null;
      clearPrompts(s);
    },
    refresh() {
      paintEngines(s);
      paint(s);
    },
    /**
     * Stop following the encoder and ask the server to stop the warm worker (the view closes).
     */
    close() {
      window.clearTimeout(s.pollTimer);
      if (s.service !== null) {
        s.service.close();
      }
    }
  };
}
