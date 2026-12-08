/**
 * Review of the boxes a model suggested on the Label screen of a box type (docs/UX.md 4.1, design of issue #212).
 *
 * A suggested box is a guess, never a label: it is drawn in the `suggestions` layer as a dashed outline (long dash
 * Likely, short dash Uncertain) with a neutral tag that names the class and the level in words, so it cannot be taken
 * for a box a person made. Only an answer of the person turns it into a label: Accept (A or Enter), Reject (X), or
 * Correct (E, or a drag, the arrows, Ctrl and the arrows, a digit): the changed box is then accepted as `corrected`
 * in the same write. Tab walks the suggestions, Uncertain first. The answers are drawn at once and sent one at a time
 * per image; a failure puts the box back with a Retry, a newer model (409 `suggestion_changed`) or another tab (409
 * `label_conflict`) reads the image again. One toast per answer offers Undo, and Ctrl+Z takes the last answer of the
 * image back with the route of the server.
 *
 * Overlapping boxes (issue #627): the smallest box under the pointer takes a press, the selected one keeps it while
 * it is under the pointer (to drag it), and a click that does not move goes on to the next box under the pointer
 * (`box-pick.js`); the boxes are drawn largest first, so a box inside another lies on top. A box the person moved
 * keeps its place when another one is selected: it waits, marked as edited, until it is accepted (as `corrected`)
 * or rejected; Esc in the Correct state puts it back. The Shapes list shows every suggestion that is drawn, selects
 * it, hides it (the eye: not drawn and not clicked, still waiting for an answer) and rejects it (Delete).
 *
 * The threshold (the slider of the screen) only hides: a suggestion whose score is under it is not drawn, not walked
 * and not answered by the keys, but it stays in the label file and comes back when the slider moves down. "Accept all
 * in this image" answers the Likely boxes that are shown, as `accepted_batch` (they stay reviewed but do not teach),
 * in one request and one undo.
 * @module components/boxes/box-review
 */

import { ApiError, api, canRetry, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { typePath } from "../../shell/types.js";
import { clampBox, HANDLES, resizeBox } from "./box-editor.js";
import { boxesUnder, clickTarget, drawOrder, pressTarget } from "../box-pick.js";
import { keepChipsInside } from "../chip-fit.js";
import { createSuggestions } from "../label-suggestion.js";
import { levelText, suggestionChip } from "../provenance-chip.js";

const CLICK_PX = 4;
const MIN_IMAGE_PX = 6;
const DENSE_FROM = 3;  // from this many suggestions only the selected or hovered one shows its tag; the others a small tick
const UNDO_TOAST_MS = 5000;
const SAME = 1e-6;

/**
 * Tell whether two relative boxes are the same one.
 * @param {number[]} a - `[x, y, w, h]`.
 * @param {number[]} b - `[x, y, w, h]`.
 * @returns {boolean} true when no side differs.
 */
function sameBox(a, b) {
  return a.every((value, index) => Math.abs(value - b[index]) < SAME);
}

/**
 * Create the review of suggested boxes.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.host - the `suggestions` layer of the canvas.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type (one of boxes).
 * @param {Object} options.session - the box session of the screen (it holds the `rev` of each image).
 * @param {Function} options.classOf - gives the class of an id (`{id, name, color}`), or undefined.
 * @param {Function} options.imageId - gives the id of the image on screen, or null.
 * @param {Function} options.onChange - called when what is drawn or selected changed (the strip repaints).
 * @param {Function} options.onSaved - called with `(imageId, state)` after the server took an answer or an undo.
 * @param {Function} options.onChanged - called with the version (or null) when the server refused an answer because a
 *   newer version replaced the suggestion: nothing was stored, and the screen offers the new version with Show.
 * @param {Function} options.announce - says a sentence through the live strip.
 * @param {Function} [options.onPick] - called with the id of a suggestion the person pressed on the image.
 * @param {Function} [options.onHover] - called with the id of the hovered suggestion, or null.
 * @returns {Object} the review: `open`, `prefetch`, `clear`, `setImage`, `setZoom`, `setPeek`, `setThreshold`, `setLevels`, `tally`,
 *   `count`, `selected`, `index`, `active`, `editing`, `setEditing`, `walk`, `select`, `accept`, `reject`,
 *   `rejectOne`, `acceptable`, `acceptAll`, `setClass`, `nudge`, `resizeBy`, `look`, `list`, `setHidden`, `setHover`, `describeOne`,
 *   `redraw`, `undo`, `canUndo`, `forgetUndo` and `refresh`.
 */
export function createBoxReview({ host, projectId, type, session, classOf, imageId, onChange, onSaved, onChanged, announce, onPick = () => {}, onHover = () => {} }) {
  const base = typePath(projectId, type);
  const reader = createSuggestions({ projectId, type });
  const surface = el("div", { class: "sg-surface" });
  host.append(surface);
  /** The images kept to measure whose suggestions the person asked to see (the others stay blind). */
  const revealed = new Set();
  /** The suggestions of the image on screen, in review order, with `pending` while an answer is on its way. */
  let items = [];
  let found = null;
  let selectedId = null;
  let editing = false;
  let size = { width: 1, height: 1 };
  /** Geometry and class the person gave to a suggestion before answering it: id -> `{bbox, class_id}`. */
  const edits = new Map();
  const undoable = new Set();
  const chains = new Map();
  let gesture = null;
  /** The score under which a suggestion is hidden by the slider (0 shows every one). */
  let threshold = 0;
  /** The levels the toggles of the bar show; a level that is off is hidden like a score under the slider. */
  let levels = new Set(["likely", "uncertain"]);
  /** The suggestions the eye of the Shapes list hides (not drawn, not clicked, not walked; still waiting). */
  let hiddenIds = new Set();
  /** The class the Shapes list shows alone (the suggestions of the others are dimmed), or null. */
  let isolatedClass = null;
  let hoverId = null;

  const minW = () => Math.min(1, MIN_IMAGE_PX / size.width);
  const minH = () => Math.min(1, MIN_IMAGE_PX / size.height);
  const shown = (item) => Number(item.score ?? 0) >= threshold && levels.has(item.level);
  const waiting = () => items.filter((item) => !item.pending && shown(item));
  const visible = (item) => shown(item) && !hiddenIds.has(item.id);
  const reachable = () => waiting().filter(visible);
  const onScreen = () => reachable().map((item) => ({ id: item.id, bbox: boxOf(item) }));

  /**
   * Give the box on screen of a suggestion (the one the person moved, or the suggested one).
   * @param {Object} item - the suggestion.
   * @returns {number[]} `[x, y, w, h]`.
   */
  function boxOf(item) {
    return edits.get(item.id)?.bbox ?? item.bbox;
  }

  /**
   * Give the class on screen of a suggestion (the one the person chose, or the suggested one).
   * @param {Object} item - the suggestion.
   * @returns {string} the class id.
   */
  function classIdOf(item) {
    return edits.get(item.id)?.class_id ?? item.class_id;
  }

  /**
   * Say what a suggested box is, for a screen reader and the tooltip.
   * @param {Object} item - the suggestion.
   * @returns {string} for example "Suggestion, Snow, Uncertain, box 2 of 22, 142 by 96 pixels. Not a label yet."
   */
  function describe(item) {
    const named = classOf(classIdOf(item));
    const bbox = boxOf(item);
    return t("ui.boxreview.describe", {
      name: named ? named.name : classIdOf(item),
      level: levelText(item.level),
      index: formatNumber(Math.max(1, waiting().indexOf(item) + 1)),
      total: formatNumber(waiting().length),
      width: formatNumber(Math.round(bbox[2] * size.width)),
      height: formatNumber(Math.round(bbox[3] * size.height)),
    });
  }

  /**
   * Place an element over a relative box.
   * @param {HTMLElement} node - the element.
   * @param {number[]} bbox - `[x, y, w, h]`.
   */
  function place(node, [x, y, w, h]) {
    node.style.left = `${x * 100}%`;
    node.style.top = `${y * 100}%`;
    node.style.width = `${w * 100}%`;
    node.style.height = `${h * 100}%`;
  }

  /**
   * Build the dashed outline of a box: a white line, a black line and the dashed line of the level between them.
   * @returns {SVGElement} the outline.
   */
  function outline() {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("class", "sg-line");
    svg.setAttribute("aria-hidden", "true");
    for (const part of ["white", "black", "dash"]) {
      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("class", `sg-${part}`);
      rect.setAttribute("width", "100%");
      rect.setAttribute("height", "100%");
      svg.append(rect);
    }
    return svg;
  }

  /**
   * Build the element of one suggested box.
   * @param {Object} item - the suggestion.
   * @returns {HTMLElement} the box with its outline, tag and (when selected) handles.
   */
  function node(item) {
    const named = classOf(classIdOf(item));
    const selected = item.id === selectedId;
    const box = el(
      "div",
      {
        class: `sg-box is-${item.level}${selected ? " is-selected" : ""}${item.pending ? " is-pending" : ""}${edits.has(item.id) ? " is-edited" : ""}${item.id === hoverId ? " is-hovered" : ""}${isolatedClass !== null && classIdOf(item) !== isolatedClass ? " is-apart" : ""}`,
        "data-sg": item.id,
        role: "img",
        "aria-label": describe(item),
        title: describe(item),
      },
      outline(),
      el("span", { class: "sg-tag" }, suggestionChip(named ?? null, item.level)),
      el("span", { class: "sg-tick", style: `--c: ${named?.color ?? "var(--suggest-on-canvas)"}`, "aria-hidden": "true" }),
    );
    place(box, boxOf(item));
    if (selected && !item.pending) {
      for (const handle of HANDLES) {
        box.append(el("span", { class: "box-handle", "data-handle": handle }));
      }
    }
    return box;
  }

  /**
   * Draw every suggestion again (the layer holds at most a few hundred boxes) and tell the screen.
   */
  function render() {
    const drawn = drawOrder(items.filter(visible).map((item) => ({ id: item.id, bbox: boxOf(item), item })));
    surface.classList.toggle("is-dense", drawn.length >= DENSE_FROM);
    surface.replaceChildren(...drawn.map((entry) => node(entry.item)));
    keepChipsInside(surface, ".sg-tag");
    onChange();
  }

  /**
   * Mark the hovered suggestion on the image without drawing the rest again.
   */
  function paintHover() {
    for (const box of surface.children) {
      box.classList.toggle("is-hovered", box.dataset.sg === hoverId);
    }
  }

  /**
   * Restyle the element of one suggestion without drawing the rest (while it is dragged).
   * @param {Object} item - the suggestion.
   */
  function restyle(item) {
    const box = surface.querySelector(`[data-sg="${CSS.escape(item.id)}"]`);
    if (box) {
      place(box, boxOf(item));
    }
  }

  /**
   * Make a suggestion the selected one. A box the person moved or reclassified keeps that change (it waits for an
   * answer), and selecting it again goes back to its Correct state.
   * @param {string|null} id - its id, or null.
   * @param {boolean} [say=false] - true to say it through the live strip (walking with the keyboard).
   */
  function select(id, say = false) {
    editing = id !== null && edits.has(id);
    selectedId = id;
    hoverId = null;  // which box the pointer would take changed with the selection
    render();
    const item = items.find((entry) => entry.id === id);
    if (say && item) {
      announce(describe(item));
    }
  }

  /**
   * Give the suggestion the next answer should go to after `id` leaves: the one after it, else the one before.
   * @param {string} id - the suggestion answered.
   * @returns {string|null} its id, or null when none is left.
   */
  function following(id) {
    const rest = reachable();
    const at = rest.findIndex((item) => item.id === id);
    const next = rest[at + 1] ?? rest[at - 1] ?? null;
    return next && next.id !== id ? next.id : null;
  }

  /**
   * Read the suggestions of an image again (after a conflict, an undo or a newer model) and show them.
   * @param {string} id - the image.
   * @returns {Promise<void>} resolves when they are shown.
   */
  async function refresh(id) {
    reader.forget(id);
    try {
      const out = await api(`${base}/labels/${id}`, { quiet: true });
      onSaved(id, session.adopt(id, out));
    } catch (error) {
      /* the screen keeps the state it has */
    }
    await open(id);
  }

  /**
   * Take the suggestions of the image into the layer.
   * @param {string} id - the image.
   * @param {Object|null} reading - the answer of the API, or null.
   */
  function show(id, reading) {
    if (imageId() !== id) {
      return;
    }
    found = reading && reading.has_suggestion ? reading : null;
    items = found ? found.boxes.map((box) => ({ ...box, pending: false })) : [];
    edits.clear();
    hiddenIds = new Set([...hiddenIds].filter((hidden) => items.some((item) => item.id === hidden)));
    editing = false;
    selectedId = reachable()[0]?.id ?? null;
    render();
    if (selectedId !== null) {
      announce(describe(reachable()[0]));
    }
  }

  /**
   * Read and draw the suggestions of an image.
   * @param {string} id - the image.
   * @returns {Promise<void>} resolves when they are drawn (nothing is drawn when the image changed meanwhile).
   */
  async function open(id) {
    const reading = await reader.load(id, revealed.has(id));
    show(id, reading);
  }

  /**
   * Build the answer of the server for one suggestion from what the person did to it.
   * @param {Object} item - the suggestion.
   * @param {boolean} reject - true for Reject.
   * @returns {Object} `{id, action, class_id?, bbox?}`.
   */
  function operation(item, reject) {
    if (reject) {
      return { id: item.id, action: "reject" };
    }
    const edit = edits.get(item.id);
    const changedClass = edit && edit.class_id !== item.class_id;
    const moved = edit && !sameBox(edit.bbox, item.bbox);
    return {
      id: item.id,
      action: changedClass ? "correct" : "accept",
      ...(changedClass ? { class_id: edit.class_id } : {}),
      ...(moved ? { bbox: edit.bbox } : {}),
    };
  }

  /**
   * Write the toast of an answer, with Undo.
   * @param {string} id - the image.
   * @param {Object} op - the answer sent.
   * @param {string} named - the name of the class of the box.
   */
  function say(id, op, named) {
    const key = op.action === "reject" ? "ui.review.rejected" : op.action === "correct" || op.bbox ? "ui.boxreview.corrected" : "ui.review.accepted";
    showToast(t(key, { name: named }), { kind: "ok", plain: true, group: "review-answer", actionLabel: t("ui.label.undo"), onAction: () => undo(id), timeout: UNDO_TOAST_MS });
  }

  /**
   * Send one answer (after the changes of the image waiting to be saved) and take its result.
   * @param {string} id - the image.
   * @param {Object} item - the suggestion.
   * @param {Object} op - the answer.
   * @param {string|null} run - the run of the suggestion the person saw.
   * @returns {Promise<void>} resolves when the answer is saved or was put back.
   */
  async function send(id, item, op, run) {
    const named = classOf(op.class_id ?? item.class_id)?.name ?? item.class_id;
    try {
      await session.flush();
      const state = session.state(id) ?? (await session.load(id));
      const out = await api(`${base}/suggestions/${id}/review`, { method: "POST", body: { rev: state.rev, run, ops: [op] }, quiet: true });
      undoable.add(id);
      reader.forget(id);
      onSaved(id, session.adopt(id, out));
      if (imageId() === id) {
        items = items.filter((entry) => entry.id !== item.id);
        edits.delete(item.id);
        render();
      }
      say(id, op, named);
    } catch (error) {
      await failed(id, item, op, run, error);
    }
  }

  /**
   * Put an answer that did not reach the server back as a suggestion, and say why.
   * @param {string} id - the image.
   * @param {Object} item - the suggestion.
   * @param {Object} op - the answer.
   * @param {string|null} run - the run of the suggestion the person saw.
   * @param {Error} error - what failed.
   * @returns {Promise<void>} resolves when the image is drawn again.
   */
  async function failed(id, item, op, run, error) {
    if (error instanceof ApiError && (error.code === "suggestion_changed" || error.code === "label_conflict")) {
      showToast(t(error.code === "suggestion_changed" ? "ui.boxreview.changed" : "ui.boxreview.conflict"), { kind: "warn", group: "review-notice" });
      if (error.code === "suggestion_changed") {
        onChanged(error.params?.model ?? null);
      }
      await refresh(id);
      return;
    }
    item.pending = false;
    if (imageId() === id) {
      selectedId = item.id;
      render();
    }
    const again = canRetry(error) ? { actionLabel: t("ui.retry"), onAction: () => { send(id, item, op, run); item.pending = true; render(); } } : {};
    showToast(`${t("ui.review.not_saved")} ${errorText(error)}`, { kind: "error", plain: true, timeout: 0, ...again });
  }

  /**
   * Answer the selected suggestion: Accept (as it is on screen, so a moved or reclassified box is `corrected`) or Reject.
   * @param {boolean} reject - true for Reject.
   * @returns {boolean} true when there was a suggestion to answer.
   */
  function answer(reject) {
    const item = items.find((entry) => entry.id === selectedId);
    const id = imageId();
    if (!item || item.pending || id === null) {
      return false;
    }
    const op = operation(item, reject);
    item.pending = true;
    const next = following(item.id);
    selectedId = next;
    editing = next !== null && edits.has(next);
    render();
    const nextItem = items.find((entry) => entry.id === next);
    const named = classOf(op.class_id ?? item.class_id)?.name ?? item.class_id;
    announce(nextItem ? t("ui.boxreview.next", { done: t(reject ? "ui.review.rejected" : "ui.review.accepted", { name: named }), name: classOf(classIdOf(nextItem))?.name ?? "", level: levelText(nextItem.level) }) : t(reject ? "ui.review.rejected" : "ui.review.accepted", { name: named }));
    const run = found?.run ?? item.run ?? null;
    chains.set(id, (chains.get(id) ?? Promise.resolve()).then(() => send(id, item, op, run)));
    return true;
  }

  /**
   * Give the suggestions "Accept all in this image" answers: the Likely ones that are shown and not on their way.
   * @returns {Object[]} the suggestions.
   */
  function acceptable() {
    return waiting().filter((item) => item.level === "likely");
  }

  /**
   * Accept every Likely suggestion that is shown, as they are, in one request (`accepted_batch`: reviewed, not
   * examples), with one toast and one Undo.
   * @returns {number} how many suggestions were sent (0 when there is none to accept).
   */
  function acceptAll() {
    const id = imageId();
    const group = acceptable();
    if (id === null || group.length === 0) {
      return 0;
    }
    for (const item of group) {
      item.pending = true;
      edits.delete(item.id);
    }
    editing = false;
    selectedId = reachable()[0]?.id ?? null;
    render();
    const run = found?.run ?? group[0].run ?? null;
    chains.set(id, (chains.get(id) ?? Promise.resolve()).then(() => sendAll(id, group, run)));
    announce(t("ui.boxreview.accepted_all", { count: group.length }));
    return group.length;
  }

  /**
   * Send "Accept all" for an image and take its result.
   * @param {string} id - the image.
   * @param {Object[]} group - the suggestions answered.
   * @param {string|null} run - the run of the suggestions the person saw.
   * @returns {Promise<void>} resolves when the answer is saved or was put back.
   */
  async function sendAll(id, group, run) {
    try {
      await session.flush();
      const state = session.state(id) ?? (await session.load(id));
      const ops = group.map((item) => ({ id: item.id, action: "accept" }));
      const out = await api(`${base}/suggestions/${id}/review`, { method: "POST", body: { rev: state.rev, run, batch: true, ops }, quiet: true });
      undoable.add(id);
      reader.forget(id);
      onSaved(id, session.adopt(id, out));
      if (imageId() === id) {
        const gone = new Set(group.map((item) => item.id));
        items = items.filter((entry) => !gone.has(entry.id));
        render();
      }
      showToast(t("ui.boxreview.accepted_all.done", { count: group.length }), { kind: "ok", plain: true, group: "review-answer", actionLabel: t("ui.label.undo"), onAction: () => undo(id), timeout: UNDO_TOAST_MS });
    } catch (error) {
      if (error instanceof ApiError && (error.code === "suggestion_changed" || error.code === "label_conflict")) {
        showToast(t(error.code === "suggestion_changed" ? "ui.boxreview.changed" : "ui.boxreview.conflict"), { kind: "warn", group: "review-notice" });
        if (error.code === "suggestion_changed") {
          onChanged(error.params?.model ?? null);
        }
        await refresh(id);
        return;
      }
      for (const item of group) {
        item.pending = false;
      }
      if (imageId() === id) {
        selectedId = group[0].id;
        render();
      }
      const again = canRetry(error) ? { actionLabel: t("ui.retry"), onAction: () => { for (const item of group) { item.pending = true; } render(); sendAll(id, group, run); } } : {};
      showToast(`${t("ui.review.not_saved")} ${errorText(error)}`, { kind: "error", plain: true, timeout: 0, ...again });
    }
  }

  /**
   * Take back the last answer of an image (the server's undo of a review) and show its suggestion again.
   * @param {string} id - the image.
   * @returns {Promise<void>} resolves when the image is drawn again.
   */
  async function undo(id) {
    if (!undoable.has(id)) {
      showToast(t("ui.label.undo.nothing"));
      return;
    }
    undoable.delete(id);  // at once: a second press while this one is on its way has nothing left to take back (it would send a revision that is already old)
    await (chains.get(id) ?? Promise.resolve());
    try {
      await session.flush();
      const state = session.state(id) ?? (await session.load(id));
      const out = await api(`${base}/suggestions/${id}/undo`, { method: "POST", body: { rev: state.rev }, quiet: true });
      onSaved(id, session.adopt(id, out));
      announce(t("ui.label.undo.done"));
      reader.forget(id);
      await open(id);
    } catch (error) {
      undoable.add(id);
      showToast(t("ui.label.undo.failed", { reason: errorText(error) }), { kind: "error" });
      await refresh(id);
    }
  }

  /**
   * Convert a pointer position into relative image coordinates.
   * @param {PointerEvent} event - the event.
   * @returns {{x: number, y: number}} the point.
   */
  function toImage(event) {
    const rect = surface.getBoundingClientRect();
    return { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height };
  }

  /**
   * Put a new geometry on the selected suggestion (it is not sent until the person accepts).
   * @param {Object} item - the suggestion.
   * @param {number[]} bbox - the box now.
   */
  function setBox(item, bbox) {
    edits.set(item.id, { class_id: classIdOf(item), bbox });
    restyle(item);
  }

  /**
   * Finish a drag: leave the box where it is and enter the Correct state. A click (no move) on a box that was
   * already selected goes on to the next box under the pointer, so repeated clicks reach every overlapping box.
   */
  function drop() {
    window.removeEventListener("pointermove", dragged);
    window.removeEventListener("pointerup", drop);
    window.removeEventListener("pointercancel", drop);
    const was = gesture;
    gesture = null;
    if (!was) {
      return;
    }
    if (!was.moved) {
      const next = was.handle ? was.item.id : clickTarget(was.under, was.before) ?? was.item.id;
      if (next !== selectedId) {
        select(next, true);
        onPick(next);
      }
      return;
    }
    editing = true;
    render();
  }

  /**
   * Follow the pointer of a drag (a move of the whole box, or a handle).
   * @param {PointerEvent} event - the event.
   */
  function dragged(event) {
    if (!gesture) {
      return;
    }
    if (!gesture.moved && Math.hypot(event.clientX - gesture.startX, event.clientY - gesture.startY) < CLICK_PX) {
      return;
    }
    gesture.moved = true;
    const at = toImage(event);
    const dx = at.x - gesture.start.x;
    const dy = at.y - gesture.start.y;
    const [x, y, w, h] = gesture.origin;
    setBox(gesture.item, gesture.handle ? resizeBox(gesture.origin, gesture.handle, dx, dy, minW(), minH()) : clampBox([x + dx, y + dy, w, h], minW(), minH()));
  }

  surface.addEventListener("pointerdown", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const box = target?.closest("[data-sg]");
    if (event.button !== 0 || !box || (event.pointerType === "touch" && !event.isPrimary)) {
      return;
    }
    const at = toImage(event);
    const handle = target.closest("[data-handle]")?.dataset.handle ?? null;
    // a handle belongs to the selected box; elsewhere the box is found by geometry, not by the element on top
    const under = boxesUnder(onScreen(), at);
    const id = handle ? box.dataset.sg : pressTarget(under, selectedId);
    const item = items.find((entry) => entry.id === id);
    if (!item || item.pending) {
      return;
    }
    event.stopPropagation();  // the canvas does not pan under a suggestion
    const before = selectedId;
    if (item.id !== selectedId) {
      select(item.id, true);
      onPick(item.id);
    }
    gesture = { item, handle, under, before, start: at, startX: event.clientX, startY: event.clientY, origin: [...boxOf(item)], moved: false };
    window.addEventListener("pointermove", dragged);
    window.addEventListener("pointerup", drop);
    window.addEventListener("pointercancel", drop);
  });
  surface.addEventListener("dblclick", (event) => event.stopPropagation());  // a double click never zooms
  surface.addEventListener("pointermove", (event) => {
    if (gesture || event.pointerType === "touch") {
      return;
    }
    const over = event.target instanceof Element && event.target.closest("[data-sg]");
    const id = over ? pressTarget(boxesUnder(onScreen(), toImage(event)), selectedId) : null;
    if (id !== hoverId) {
      hoverId = id;
      paintHover();
      onHover(id);
    }
  });
  surface.addEventListener("pointerleave", () => {
    if (hoverId !== null && !gesture) {
      hoverId = null;
      paintHover();
      onHover(null);
    }
  });

  return {
    open,
    /**
     * Tell whether a suggestion that waits for an answer is drawn under a point (the Box tool asks before a click
     * begins a box, issue #646).
     * @param {{x: number, y: number}} point - the point, relative to the image.
     * @returns {boolean} true when one is.
     */
    hasAt: (point) => boxesUnder(onScreen(), point).length > 0,
    /**
     * Select the suggestion a click at a point takes (the Box tool, issue #646): the smallest one there, and a
     * repeated click goes on to the next one under the pointer, as with the Select tool.
     * @param {{x: number, y: number}} point - the point, relative to the image.
     */
    pickAt(point) {
      const next = clickTarget(boxesUnder(onScreen(), point), selectedId);
      if (next === null) {
        return;
      }
      if (next !== selectedId) {
        select(next, true);
      }
      onPick(next);  // a box of the person gives up the selection
    },
    /**
     * Drop every suggestion read so far (a newer version was chosen to be shown).
     */
    forgetAll() {
      reader.clear();
    },
    /**
     * Show the suggestions of an image kept to measure (they stay hidden until the person asks).
     * @param {string} id - the image.
     * @returns {Promise<void>} resolves when they are drawn.
     */
    reveal(id) {
      revealed.add(id);
      return open(id);
    },
    /**
     * Tell whether the suggestions of an image kept to measure were asked for.
     * @param {string} id - the image.
     * @returns {boolean} true when they were.
     */
    revealed: (id) => revealed.has(id),
    /**
     * Read the suggestions of an image a moment before it is shown.
     * @param {string} id - the image.
     */
    prefetch(id) {
      reader.load(id);
    },
    /**
     * Draw nothing (no image, or the person left the screen).
     */
    clear() {
      found = null;
      items = [];
      edits.clear();
      editing = false;
      selectedId = null;
      render();
    },
    /**
     * Tell the review the size of the image on screen, in pixels (the readouts and the arrow keys use it).
     * @param {number} width - the width.
     * @param {number} height - the height.
     */
    setImage(width, height) {
      size = { width, height };
    },
    /**
     * Keep the lines a constant number of screen pixels.
     * @param {number} zoom - the zoom of the canvas (1 is "fit").
     */
    setZoom(zoom) {
      host.style.setProperty("--zoom", String(zoom));
      keepChipsInside(surface, ".sg-tag");
    },
    /**
     * Hide the suggestions while H is held, or show them again.
     * @param {boolean} on - true to hide.
     */
    setPeek(on) {
      host.classList.toggle("is-peek", on);
    },
    /**
     * Hide the suggestions whose score is under a threshold (the slider); the others keep their place.
     * @param {number} value - the score from which a suggestion is shown (0 shows all).
     */
    setThreshold(value) {
      threshold = value;
      if (!reachable().some((entry) => entry.id === selectedId)) {
        editing = false;
        selectedId = reachable()[0]?.id ?? null;
      }
      render();
    },
    /**
     * Show only the suggestions of some levels (the toggles of the bar); the others stay stored and come back.
     * @param {Set<string>} next - the levels to show (`likely`, `uncertain`).
     */
    setLevels(next) {
      levels = new Set(next);
      if (!reachable().some((entry) => entry.id === selectedId)) {
        editing = false;
        selectedId = reachable()[0]?.id ?? null;
      }
      render();
    },
    /**
     * Count the suggestions of the image that wait for an answer.
     * @returns {{shown: number, total: number}} those the slider shows, and all of them.
     */
    tally() {
      const open = items.filter((entry) => !entry.pending);
      return { shown: open.filter(shown).length, total: open.length };
    },
    acceptable: () => acceptable().length,
    acceptAll,
    count: () => waiting().length,
    selected: () => items.find((entry) => entry.id === selectedId && !entry.pending) ?? null,
    index: () => waiting().findIndex((entry) => entry.id === selectedId),
    /**
     * Describe a suggestion for the strip.
     * @param {Object} item - the suggestion.
     * @returns {{name: string, color: string|null, level: string, text: string, classId: string}} what the strip shows.
     */
    look(item) {
      const named = classOf(classIdOf(item));
      return { name: named?.name ?? classIdOf(item), color: named?.color ?? null, level: item.level, text: describe(item), classId: classIdOf(item) };
    },
    /** Tell whether there is a suggestion the keys answer (one is selected and nothing is on its way). */
    active: () => items.some((entry) => entry.id === selectedId && !entry.pending),
    editing: () => editing,
    /**
     * Enter or leave the Correct state of the selected suggestion (leaving drops what was not accepted).
     * @param {boolean} on - true to enter.
     */
    setEditing(on) {
      if (on && !this.active()) {
        return;
      }
      if (!on) {
        edits.delete(selectedId);
      }
      editing = on;
      render();
    },
    /**
     * Select the next or the previous suggestion in review order (Tab), going round at the ends.
     * @param {number} step - 1 or -1.
     * @returns {boolean} true when there is a suggestion to select.
     */
    walk(step) {
      const rest = reachable();
      if (rest.length === 0) {
        return false;
      }
      const at = rest.findIndex((entry) => entry.id === selectedId);
      select(rest[(at + step + rest.length) % rest.length].id, true);
      return true;
    },
    select,
    accept: () => answer(false),
    reject: () => answer(true),
    /**
     * Reject one suggestion (Delete on its row of the Shapes list).
     * @param {string} id - the suggestion.
     * @returns {boolean} true when it was answered.
     */
    rejectOne(id) {
      if (!items.some((entry) => entry.id === id && !entry.pending)) {
        return false;
      }
      selectedId = id;
      return answer(true);
    },
    /**
     * Give the suggestions the Shapes list shows: those the slider and the levels show, waiting for an answer.
     * @returns {Array<{id: string, class_id: string, bbox: number[], level: string, edited: boolean}>} one row per
     *   suggestion, in review order, with the class and the box on screen.
     */
    list() {
      return waiting().map((item) => ({ id: item.id, class_id: classIdOf(item), bbox: [...boxOf(item)], level: item.level, edited: edits.has(item.id) }));
    },
    /**
     * Hide suggestions (the eye of the Shapes list) and dim those of the other classes.
     * @param {Set<string>} ids - the suggestions to hide.
     * @param {string|null} classId - the class shown alone, or null.
     */
    setHidden(ids, classId) {
      hiddenIds = new Set(ids);
      isolatedClass = classId;
      if (selectedId !== null && hiddenIds.has(selectedId)) {
        selectedId = following(selectedId);
        editing = selectedId !== null && edits.has(selectedId);
      }
      render();
    },
    /**
     * Highlight a suggestion (the Shapes list hovers its row).
     * @param {string|null} id - the suggestion, or null.
     */
    setHover(id) {
      hoverId = id;
      paintHover();
    },
    /**
     * Describe one suggestion for a screen reader (its row in the Shapes list).
     * @param {string} id - the suggestion.
     * @returns {string} the sentence, or "" when it is not on the image.
     */
    describeOne(id) {
      const item = items.find((entry) => entry.id === id);
      return item ? describe(item) : "";
    },
    /**
     * Give the selected suggestion another class before it is accepted (a digit in the Correct state).
     * @param {string} classId - the class.
     */
    setClass(classId) {
      const item = this.selected();
      if (item) {
        edits.set(item.id, { bbox: boxOf(item), class_id: classId });
        editing = true;
        render();
      }
    },
    /**
     * Move the selected suggestion by pixels of the image (arrows in the Correct state).
     * @param {number} dx - pixels to the right.
     * @param {number} dy - pixels down.
     */
    nudge(dx, dy) {
      const item = this.selected();
      if (item) {
        const [x, y, w, h] = boxOf(item);
        setBox(item, clampBox([x + dx / size.width, y + dy / size.height, w, h], minW(), minH()));
      }
    },
    /**
     * Resize the selected suggestion by pixels of the image, from its bottom right corner (Ctrl and arrows).
     * @param {number} dx - pixels wider.
     * @param {number} dy - pixels taller.
     */
    resizeBy(dx, dy) {
      const item = this.selected();
      if (item) {
        setBox(item, resizeBox(boxOf(item), "se", dx / size.width, dy / size.height, minW(), minH()));
      }
    },
    undo,
    canUndo: (id) => undoable.has(id),
    /**
     * Forget that the last write of an image was an answer (a person changed its boxes after it).
     * @param {string} id - the image.
     */
    forgetUndo(id) {
      undoable.delete(id);
    },
    redraw: render,
    refresh,
  };
}
