/**
 * The methods of a review, in three groups that `createMaskReview` joins.
 * @module components/shapes/review-api
 */

import { t } from "../../shell/i18n.js";
import { clickTarget } from "../boxes/box-pick.js";
import { acceptable, acceptAll, answer, open, refresh, select, settled, undo } from "../review/review-answers.js";
import { atEdge, clear, describeOne, look, rejectOne, setHidden, setImage, setZoom, walk } from "../review/review-core.js";
import {
  canRedoEdit, canUndoEdit, forgetEdits, recordEdit, redoEdit, undoEdit,
} from "../review/review-edits.js";
import { classIdOf, reachable, scored, shown, waiting } from "./review-derived.js";
import { paintHover, render } from "./review-draw.js";
import { heldAt } from "./review-pointer.js";

/**
 * The methods of the review that open it, show the suggestions and set the view: the image, the zoom and the threshold.
 * @param {Object} s - the state of the review.
 * @returns {Object} the methods.
 */
export function reviewViewApi(s) {
  return {
    open: (...args) => open(s, ...args),
    hasAt: (point) => heldAt(s, point).length > 0,
    pickAt(point) {
      const next = clickTarget(heldAt(s, point), s.selectedId);
      if (next === null) {
        return;
      }
      if (next !== s.selectedId) {
        select(s, next, true);
      }
      s.onPick(next);
    },
    forgetAll() {
      s.reader.clear();
    },
    reveal(id) {
      s.revealed.add(id);
      return open(s, id);
    },
    revealed: (id) => s.revealed.has(id),
    prefetch(id) {
      s.reader.prefetch(id);
    },
    clear: () => clear(s),
    setImage: (width, height) => setImage(s, width, height),
    setZoom: (zoom) => setZoom(s, zoom),
    setPeek(on) {
      s.host.classList.toggle("is-peek", on);
    },
    /**
     * Hide the suggestions whose score is under a threshold (the slider); only with real scores.
     * @param {number} value - the score from which a suggestion is shown (0 shows all).
     */
    setThreshold(value) {
      s.threshold = value;
      if (!reachable(s).some((entry) => entry.id === s.selectedId)) {
        s.editing = false;
        s.selectedId = reachable(s)[0]?.id ?? null;
      }
      render(s);
    },
    scored: (...args) => scored(s, ...args),
    /**
     * Give the version that wrote the suggestions of the image on screen.
     * @returns {number|null} the version, or null when the image has none.
     */
    model: () => (Number.isInteger(s.found?.model) ? s.found.model : null),
    /**
     * Give the scores of the suggestions of the image on screen, from the lowest, for the steps of the slider.
     * @returns {number[]} the scores.
     */
    scores: () => s.items.filter((item) => !item.pending && item.score != null).map((item) => Number(item.score)).sort((first, second) => first - second),
    tally() {
      const open = s.items.filter((entry) => !entry.pending);
      return { shown: open.filter((item) => shown(s, item)).length, total: open.length };
    }
  };
}

/**
 * The methods of the review that walk the suggestions, answer them and correct them.
 * @param {Object} s - the state of the review.
 * @returns {Object} the methods.
 */
export function reviewAnswerApi(s) {
  return {
    acceptable: () => acceptable(s).length,
    acceptAll: (...args) => acceptAll(s, ...args),
    settled: (id) => settled(s, id),
    count: () => waiting(s).length,
    selected: () => s.items.find((entry) => entry.id === s.selectedId && !entry.pending) ?? null,
    index: () => waiting(s).findIndex((entry) => entry.id === s.selectedId),
    look: (item) => look(s, item),
    active: () => s.items.some((entry) => entry.id === s.selectedId && !entry.pending),
    editing: () => s.editing,
    setEditing(on) {
      if (on && !this.active()) {
        return;
      }
      if (!on) {
        const item = s.items.find((entry) => entry.id === s.selectedId);
        if (item) {
          s.fix.restore(item);
        }
        s.edits.delete(s.selectedId);
        forgetEdits(s);
        s.fix.hideRing();
      }
      s.editing = on;
      render(s);
    },
    /**
     * Give the brush of Correct to the strip: its tool, its size and the steps back.
     * @returns {Object} `tool`, `setTool`, `size`, `setSize`, `resize`, `undoStroke`, `restore`, `touched` and `reduced`.
     */
    brush: () => ({
      tool: s.fix.tool,
      setTool: s.fix.setTool,
      size: s.fix.size,
      setSize: s.fix.setSize,
      resize: s.fix.resize,
      undoStroke() {
        const item = s.items.find((entry) => entry.id === s.selectedId && !entry.pending);
        return Boolean(s.editing && item?.set && s.fix.undo(item));
      },
      restore() {
        const item = s.items.find((entry) => entry.id === s.selectedId && !entry.pending);
        if (item?.set && s.fix.restore(item)) {
          s.announce(t("ui.maskreview.fix.restored"));
        }
      },
      touched() {
        const item = s.items.find((entry) => entry.id === s.selectedId && !entry.pending);
        return Boolean(item?.set && s.fix.touched(item));
      },
      reduced: () => s.fix.reduced(s.items.find((entry) => entry.id === s.selectedId && !entry.pending) ?? null),
    }),
    atEdge: (step) => atEdge(s, step),
    walk: (step) => walk(s, step),
    select: (...args) => select(s, ...args),
    accept: () => answer(s, false),
    reject: () => answer(s, true),
    rejectOne: (id) => rejectOne(s, id),
    list() {
      return waiting(s).map((item) => ({ id: item.id, class_id: classIdOf(s, item), bbox: [...item.bbox], level: item.level, kind: item.kind, track: item.track, edited: s.edits.has(item.id) }));
    },
    /**
     * Select the first suggested region that is shown and accept it as it is (click-to-segment offers this).
     * @returns {boolean} true when a region was answered.
     */
    acceptRegion() {
      const region = reachable(s).find((item) => item.kind === "region");
      if (!region) {
        return false;
      }
      s.selectedId = region.id;
      return answer(s, false);
    }
  };
}

/**
 * The methods of the review that change one suggestion: the class, the size, the undo and the redraw.
 * @param {Object} s - the state of the review.
 * @returns {Object} the methods.
 */
export function reviewEditApi(s) {
  return {
    setHidden: (ids, classId) => setHidden(s, ids, classId),
    setHover(id) {
      s.hoverId = id;
      paintHover(s);
    },
    describeOne: (id) => describeOne(s, id),
    setClass(classId) {
      const item = this.selected();
      if (item) {
        recordEdit(s, item.id);
        s.edits.set(item.id, classId);
        s.editing = true;
        render(s);
      }
    },
    nudge() {
      /* a suggested mask has no box to move: Correct changes its class */
    },
    resizeBy() {
      /* a suggested mask has no box to resize */
    },
    undo: (...args) => undo(s, ...args),
    undoEdit: () => undoEdit(s),
    redoEdit: () => redoEdit(s),
    canUndoEdit: () => canUndoEdit(s),
    canRedoEdit: () => canRedoEdit(s),
    canUndo: (id) => s.undoable.has(id),
    forgetUndo(id) {
      s.undoable.delete(id);
    },
    redraw: () => render(s),
    refresh: (...args) => refresh(s, ...args)
  };
}
