/**
 * The changes to the boxes of the image (add, move, resize, delete, select, class) and the calls the screen makes on the editor, gathered in `EDITOR_API` and bound to one state by `createBoxEditor`.
 * @module components/boxes/box-editor-api
 */

import { clampBox, cycleIndex, groupShift, minH, minW, nextBoxId, resizeBox, shiftBox } from "./box-geometry.js";
import { DUPLICATE_SHIFT, NEW_BOX_SHARE } from "./box-editor-state.js";
import { withFlag } from "../object-flags.js";
import { confirmed, settled, withTrack } from "../object-tracks.js";
import { describe, detailText, paintHover, render, showCorner, sizeText } from "./box-editor-view.js";

/**
 * Give the editor the size of the image on screen (in pixels of the original).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number} width - the width.
 * @param {number} height - the height.
 */
function setImage(s, width, height) {
  s.size = { width: Math.max(1, width), height: Math.max(1, height) };
}

/**
 * Show the boxes of an image (after loading it, an undo or a redo); the selected boxes that are still there stay
 * selected.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {Object[]} next - the boxes `{id, class_id, bbox, source}`.
 * @param {Iterable<string>} [seen] - ids used before on this image (new ids never take them again).
 */
function setBoxes(s, next, seen = []) {
  s.boxes = next.map((box) => ({ ...box, bbox: [...box.bbox] }));
  s.taken = new Set([...seen, ...s.boxes.map((box) => box.id)]);
  s.group = new Set(s.boxes.filter((box) => s.group.has(box.id)).map((box) => box.id));
  if (!s.group.has(s.selectedId)) {
    s.selectedId = [...s.group].at(-1) ?? null;
  }
  s.gesture = null;
  s.draft.hidden = true;
  render(s);
}

/**
 * Give a copy of the boxes of the image.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {Object[]} the boxes, each with its own `bbox`.
 */
function listBoxes(s) {
  return s.boxes.map((box) => ({ ...box, bbox: [...box.bbox] }));
}

/**
 * Give the selected box when it is the only one selected.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {Object|null} the box, or null (no box, or several, are selected).
 */
function selectedBox(s) {
  return s.group.size > 1 ? null : s.boxes.find((box) => box.id === s.selectedId) ?? null;
}

/**
 * Add a box to the selection, or take it out (Shift or Ctrl and a click, on the image or in the Shapes list).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} id - the box id.
 */
export function toggle(s, id) {
  if (!s.boxes.some((box) => box.id === id)) {
    return;
  }
  if (s.group.has(id)) {
    s.group.delete(id);
    s.selectedId = s.selectedId === id ? selectedIds(s).at(-1) ?? null : s.selectedId;
  } else {
    s.group.add(id);
    s.selectedId = id;
  }
  render(s);
  tell(s);
}

/**
 * Add to the selection every box from the selected one to another, in the order of the list (Shift and a click on
 * a row of the Shapes list).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} id - the box the range ends at.
 */
function extendTo(s, id) {
  const from = s.boxes.findIndex((box) => box.id === s.selectedId);
  const to = s.boxes.findIndex((box) => box.id === id);
  if (from === -1 || to === -1) {
    select(s, id);
    return;
  }
  for (const box of s.boxes.slice(Math.min(from, to), Math.max(from, to) + 1)) {
    s.group.add(box.id);
  }
  s.selectedId = id;
  render(s);
  tell(s);
}

/**
 * Select every box of the image that is shown (Ctrl+A).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {boolean} true when there was a box to select.
 */
function selectAll(s) {
  const ids = s.boxes.filter((box) => !s.hiddenIds.has(box.id)).map((box) => box.id);
  if (ids.length === 0) {
    return false;
  }
  s.group = new Set(ids);
  s.selectedId = ids.at(-1);
  render(s);
  tell(s);
  return true;
}

/**
 * Add to the selection every shown box that lies whole inside an area (Shift and a drag on empty space).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number[]} area - the area, relative `[x, y, w, h]`.
 * @returns {number} how many boxes were added.
 */
export function selectWithin(s, area) {
  const [x, y, w, h] = area;
  const inside = s.boxes.filter(({ id, bbox }) => !s.hiddenIds.has(id) && !s.group.has(id)
    && bbox[0] >= x && bbox[1] >= y && bbox[0] + bbox[2] <= x + w && bbox[1] + bbox[3] <= y + h);
  for (const box of inside) {
    s.group.add(box.id);
  }
  s.selectedId = inside.at(-1)?.id ?? s.selectedId;
  render(s);
  tell(s);
  return inside.length;
}

/**
 * Give the ids of the selected boxes, in the order of the list.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {string[]} the ids (empty when nothing is selected).
 */
export function selectedIds(s) {
  return s.boxes.filter((box) => s.group.has(box.id)).map((box) => box.id);
}

/**
 * Highlight a box (the Shapes list hovers it) and dim the others.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string|null} id - the box id, or null.
 */
function setHover(s, id) {
  const previous = s.hoverId;
  s.hoverId = id;
  paintHover(s, previous);
}

/**
 * Change the tool.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {"select"|"box"|"pan"} next - the tool.
 */
function setTool(s, next) {
  s.tool = next;
  s.corner = null;
  showCorner(s, null);
  s.gesture = null;
  s.draft.hidden = true;
  s.surface.dataset.tool = next;
  render(s);
}

/**
 * Give the tool now.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {"select"|"box"|"pan"} the tool.
 */
function currentTool(s) {
  return s.tool;
}

/**
 * Keep the lines a constant number of screen pixels.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number} zoom - the zoom of the canvas (1 is "fit").
 */
function setZoom(s, zoom) {
  s.host.style.setProperty("--zoom", String(zoom));
  render(s);
}

/**
 * Set the fill of the boxes.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number} percent - 0 to 100.
 */
function setFill(s, percent) {
  s.host.style.setProperty("--box-fill", String(percent));
}

/**
 * Hide every overlay while H is held, to see the raw pixels.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {boolean} on - true to hide.
 */
function setPeek(s, on) {
  s.host.classList.toggle("is-peek", on);
}

/**
 * Move the selected boxes together by some pixels of the image (arrow keys); the group stops at the edge.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number} dx - pixels to the right.
 * @param {number} dy - pixels down.
 * @returns {boolean} true when a box moved.
 */
function nudge(s, dx, dy) {
  const moving = s.boxes.filter((box) => s.group.has(box.id));
  if (moving.length === 0) {
    return false;
  }
  const [mx, my] = groupShift(moving.map((box) => box.bbox), dx / s.size.width, dy / s.size.height);
  commit(s, s.boxes.map((item) => (s.group.has(item.id) ? { ...item, bbox: shiftBox(item.bbox, mx, my) } : item)), "move", true);
  return true;
}

/**
 * Grow or shrink the selected box from its bottom-right corner (Ctrl and the arrow keys).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number} dw - pixels wider.
 * @param {number} dh - pixels taller.
 * @returns {boolean} true when a box changed.
 */
function resizeBy(s, dw, dh) {
  const box = selectedBox(s);
  if (!box) {
    return false;
  }
  const bbox = resizeBox(box.bbox, "se", dw / s.size.width, dh / s.size.height, minW(s), minH(s));
  commit(s, s.boxes.map((item) => (item.id === box.id ? { ...item, bbox } : item)), "resize", true);
  return true;
}

/**
 * Add a box of the current class in the middle of what is on screen (the keyboard way to draw).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {{x: number, y: number, w: number, h: number}} view - the visible part of the image, relative.
 */
function addAtCentre(s, view) {
  const w = Math.max(minW(s), view.w * NEW_BOX_SHARE);
  const h = Math.max(minH(s), view.h * NEW_BOX_SHARE);
  add(s, [view.x + (view.w - w) / 2, view.y + (view.h - h) / 2, w, h]);
}

/**
 * Delete the selected boxes (one undoable change).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {boolean} true when a box was deleted.
 */
function deleteSelected(s) {
  if (s.group.size === 0) {
    return false;
  }
  const gone = s.group;
  choose(s, null);
  commit(s, s.boxes.filter((box) => !gone.has(box.id)), "delete");
  tell(s);
  return true;
}

/**
 * Hide boxes (the eye of the Shapes list: not drawn, not hit-tested) and dim the boxes of the other classes.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {Set<string>} ids - the ids of the boxes to hide.
 * @param {string|null} classId - the class shown alone (the others are dimmed), or null.
 */
function setVisibility(s, ids, classId) {
  s.hiddenIds = ids;
  s.isolatedClass = classId;
  render(s);
}

/**
 * Add a copy of a box, a little to the right and down, and select it.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} id - the id of the box to copy.
 * @returns {boolean} true when the box was copied.
 */
function duplicate(s, id) {
  const box = s.boxes.find((item) => item.id === id);
  if (!box) {
    return false;
  }
  const [x, y, w, h] = box.bbox;
  const bbox = clampBox([Math.min(x + DUPLICATE_SHIFT, 1 - w), Math.min(y + DUPLICATE_SHIFT, 1 - h), w, h], minW(s), minH(s));
  const copy = confirmed(withTrack({ ...box, id: nextBoxId(s.taken), bbox, source: "human" }, null));  // another object: no track
  choose(s, copy.id);
  commit(s, [...s.boxes, copy], "add");
  tell(s);
  return true;
}

/**
 * Delete every box of the image (one undoable change).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {boolean} true when there was a box to delete.
 */
function deleteAll(s) {
  if (s.boxes.length === 0) {
    return false;
  }
  choose(s, null);
  tell(s);
  commit(s, [], "delete");
  return true;
}

/**
 * Delete one box (the Shapes list).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} id - the box id.
 */
function deleteBox(s, id) {
  const was = s.group.delete(id);
  if (s.selectedId === id) {
    s.selectedId = selectedIds(s).at(-1) ?? null;
  }
  if (was) {
    tell(s);
  }
  commit(s, s.boxes.filter((box) => box.id !== id), "delete");
}

/**
 * Give the selected boxes another class (one undoable change).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} classId - the class id.
 * @returns {boolean} true when a box changed.
 */
function setClassOfSelected(s, classId) {
  if (!s.boxes.some((item) => s.group.has(item.id) && item.class_id !== classId)) {
    return false;
  }
  commit(s, s.boxes.map((item) => (s.group.has(item.id) ? { ...item, class_id: classId } : item)), "class");
  return true;
}

/**
 * Set or clear a flag (occluded, truncated, difficult) of a box (the check boxes of the Shapes list).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} id - the box id.
 * @param {string} name - the flag.
 * @param {boolean} on - true to set it.
 * @returns {boolean} true when the box changed.
 */
function setFlag(s, id, name, on) {
  const box = s.boxes.find((item) => item.id === id);
  if (!box || (box[name] === true) === on) {
    return false;
  }
  commit(s, s.boxes.map((item) => (item.id === id ? withFlag(item, name, on) : item)), "flag");
  return true;
}

/**
 * Give a box a track (the Track of the Shapes list), or take it away.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} id - the box id.
 * @param {number|null} track - the track (from 1), or null for none.
 * @returns {boolean} true when the box changed.
 */
function setTrack(s, id, track) {
  const box = s.boxes.find((item) => item.id === id);
  if (!box || (box.track ?? null) === track) {
    return false;
  }
  commit(s, s.boxes.map((item) => (item.id === id ? withTrack(item, track) : item)), "track");
  return true;
}

/**
 * Confirm a box filled between the keyframes of its track as it is: it loses its mark and counts as given by a person.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} id - the box id.
 * @returns {boolean} true when the box had the mark.
 */
function confirmFilled(s, id) {
  const box = s.boxes.find((item) => item.id === id);
  if (box?.interpolated !== true) {
    return false;
  }
  commit(s, s.boxes.map((item) => (item.id === id ? confirmed(item) : item)), "confirm");
  return true;
}

/**
 * Stop a drag that is running (Esc).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {boolean} true when there was one.
 */
function cancel(s) {
  if (s.gesture === null && s.corner === null) {
    return false;
  }
  s.gesture = null;
  s.corner = null;
  showCorner(s, null);
  s.draft.hidden = true;
  s.readout.hidden = true;
  render(s);
  return true;
}

/**
 * Select the next or the previous box (Tab and Shift+Tab).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number} step - 1 or -1.
 * @returns {Object|null} the box now selected.
 */
function walk(s, step) {
  if (s.boxes.length === 0) {
    return null;
  }
  const index = s.boxes.findIndex((box) => box.id === s.selectedId);
  const next = index === -1 ? (step > 0 ? 0 : s.boxes.length - 1) : cycleIndex(index, step, s.boxes.length);
  select(s, s.boxes[next].id);
  return s.boxes[next];
}

/**
 * Tell whether Tab has nothing more to walk to: the last box is selected (Tab) or the first one (Shift+Tab), so the
 * key leaves the image and the focus order goes on (WCAG 2.1.2).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number} step - 1 or -1.
 * @returns {boolean} true when the walk is at its end in that direction.
 */
function atEdge(s, step) {
  const index = s.boxes.findIndex((box) => box.id === s.selectedId);
  return index !== -1 && index === (step > 0 ? s.boxes.length - 1 : 0);
}

/**
 * The functions that make the object `createBoxEditor` returns: each takes the state of the editor first (the object
 * binds it), and the keys are the names the screen calls.
 */
export const EDITOR_API = {
  setImage,
  setBoxes,
  boxes: listBoxes,
  select,
  selected: selectedBox,
  selectedIds,
  toggle,
  extendTo,
  selectAll,
  setHover,
  setTool,
  tool: currentTool,
  setZoom,
  setFill,
  setPeek,
  nudge,
  resizeBy,
  addAtCentre,
  deleteSelected,
  setVisibility,
  duplicate,
  deleteAll,
  deleteBox,
  setClassOfSelected,
  setFlag,
  setTrack,
  confirmFilled,
  cancel,
  walk,
  atEdge,
  describe,
  sizeText,
  detailText,
  render,
};

/**
 * Hand a new list to the screen and draw it.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {Object[]} next - the boxes.
 * @param {string} kind - what changed.
 * @param {boolean} [keyed=false] - true for a press of the arrow keys: the screen joins a run of them in one undo step.
 */
export function commit(s, next, kind, keyed = false) {
  const boxes = settled(s.boxes, next);  // a filled box a person moved or reclassified is a keyframe from now on
  s.boxes = boxes;
  for (const box of boxes) {
    s.taken.add(box.id);
  }
  render(s);
  s.onCommit(boxes.map((box) => ({ ...box, bbox: [...box.bbox] })), kind, keyed);
}

/**
 * Select a box alone (or none) and tell the screen.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string|null} id - the box id.
 */
export function select(s, id) {
  choose(s, s.boxes.some((box) => box.id === id) ? id : null);
  render(s);
  tell(s);
}

/**
 * Make one box the whole selection (or none), without drawing.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string|null} id - the box id.
 */
export function choose(s, id) {
  s.selectedId = id;
  s.group = id === null ? new Set() : new Set([id]);
}

/**
 * Tell the screen what is selected: the box when it is alone (null when none or several) and every selected id.
 * @param {Object} s - the state of the editor (`createEditorState`).
 */
export function tell(s) {
  s.onSelect(s.group.size > 1 ? null : s.selectedId, selectedIds(s));
}

/**
 * Add a box of the current class and select it.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number[]} bbox - the box.
 */
export function add(s, bbox) {
  const item = s.currentClass();
  if (!item) {
    return;
  }
  const box = { id: nextBoxId(s.taken), class_id: item.id, bbox: clampBox(bbox, minW(s), minH(s)), source: "human" };
  choose(s, box.id);
  commit(s, [...s.boxes, box], "add");
  tell(s);
}
