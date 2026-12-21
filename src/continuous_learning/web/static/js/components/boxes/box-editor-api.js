/**
 * The changes to the boxes of the image (add, move, resize, delete, select, class) and the calls the screen makes on the editor, gathered in `EDITOR_API` and bound to one state by `createBoxEditor`.
 * @module components/boxes/box-editor-api
 */

import { clampBox, cycleIndex, nextBoxId, resizeBox } from "./box-geometry.js";
import { DUPLICATE_SHIFT, NEW_BOX_SHARE, minH, minW } from "./box-editor-state.js";
import { withFlag } from "../object-flags.js";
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
 * Show the boxes of an image (after loading it, an undo or a redo); the selection stays when its box does.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {Object[]} next - the boxes `{id, class_id, bbox, source}`.
 * @param {Iterable<string>} [seen] - ids used before on this image (new ids never take them again).
 */
function setBoxes(s, next, seen = []) {
  s.boxes = next.map((box) => ({ ...box, bbox: [...box.bbox] }));
  s.taken = new Set([...seen, ...s.boxes.map((box) => box.id)]);
  if (!s.boxes.some((box) => box.id === s.selectedId)) {
    s.selectedId = null;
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
 * Give the selected box.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {Object|null} the box, or null.
 */
function selectedBox(s) {
  return s.boxes.find((box) => box.id === s.selectedId) ?? null;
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
 * Move the selected box by some pixels of the image (arrow keys).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {number} dx - pixels to the right.
 * @param {number} dy - pixels down.
 * @returns {boolean} true when a box moved.
 */
function nudge(s, dx, dy) {
  const box = s.boxes.find((item) => item.id === s.selectedId);
  if (!box) {
    return false;
  }
  const [x, y, w, h] = box.bbox;
  const bbox = [Math.min(1 - w, Math.max(0, x + dx / s.size.width)), Math.min(1 - h, Math.max(0, y + dy / s.size.height)), w, h];
  commit(s, s.boxes.map((item) => (item.id === box.id ? { ...item, bbox } : item)), "move");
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
  const box = s.boxes.find((item) => item.id === s.selectedId);
  if (!box) {
    return false;
  }
  const bbox = resizeBox(box.bbox, "se", dw / s.size.width, dh / s.size.height, minW(s), minH(s));
  commit(s, s.boxes.map((item) => (item.id === box.id ? { ...item, bbox } : item)), "resize");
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
 * Delete the selected box.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {boolean} true when a box was deleted.
 */
function deleteSelected(s) {
  if (s.selectedId === null) {
    return false;
  }
  const id = s.selectedId;
  s.selectedId = null;
  commit(s, s.boxes.filter((box) => box.id !== id), "delete");
  s.onSelect(null);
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
  const copy = { ...box, id: nextBoxId(s.taken), bbox, source: "human" };
  s.selectedId = copy.id;
  commit(s, [...s.boxes, copy], "add");
  s.onSelect(copy.id);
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
  s.selectedId = null;
  s.onSelect(null);
  commit(s, [], "delete");
  return true;
}

/**
 * Delete one box (the Shapes list).
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} id - the box id.
 */
function deleteBox(s, id) {
  if (s.selectedId === id) {
    s.selectedId = null;
    s.onSelect(null);
  }
  commit(s, s.boxes.filter((box) => box.id !== id), "delete");
}

/**
 * Give the selected box another class.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string} classId - the class id.
 * @returns {boolean} true when a box changed.
 */
function setClassOfSelected(s, classId) {
  const box = s.boxes.find((item) => item.id === s.selectedId);
  if (!box || box.class_id === classId) {
    return false;
  }
  commit(s, s.boxes.map((item) => (item.id === box.id ? { ...item, class_id: classId } : item)), "class");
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
 */
export function commit(s, next, kind) {
  s.boxes = next;
  for (const box of next) {
    s.taken.add(box.id);
  }
  render(s);
  s.onCommit(next.map((box) => ({ ...box, bbox: [...box.bbox] })), kind);
}

/**
 * Select a box (or none) and tell the screen.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {string|null} id - the box id.
 */
export function select(s, id) {
  s.selectedId = s.boxes.some((box) => box.id === id) ? id : null;
  render(s);
  s.onSelect(s.selectedId);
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
  s.selectedId = box.id;
  commit(s, [...s.boxes, box], "add");
  s.onSelect(s.selectedId);
}
