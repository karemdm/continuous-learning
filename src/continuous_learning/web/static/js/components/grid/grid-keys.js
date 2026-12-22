/**
 * The selection of the image grid and what the mouse and the keyboard do on it: click, Shift-click for a range,
 * Ctrl or Command-click to add; arrows, Page Up and Down, Home, End, Space, Enter, Ctrl+A and Escape. A position
 * whose row is not drawn is scrolled to (and its page read) before it takes the focus.
 * @module components/grid/grid-keys
 */

import { cellAt, ensureImage, measure, readMatchingIds, readSelectedImages, scrollToIndex, syncTabStop } from "./grid-window.js";

/**
 * Give the images read so far, in order (the pages not read yet are left out).
 * @param {Object} s - the state of the grid.
 * @returns {Object[]} the images.
 */
export function loadedImages(s) {
  return s.images.filter(Boolean);
}

/**
 * Show the selection on the boxes drawn and tell the page.
 * @param {Object} s - the state of the grid.
 */
export function paintSelection(s) {
  for (const cell of s.list.children) {
    cell.setAttribute("aria-selected", String(s.selected.has(cell.dataset.id)));
  }
  s.changed();
}

/**
 * Make one position the one the Tab key lands on, scrolling to it first when asked to focus it.
 * @param {Object} s - the state of the grid.
 * @param {number} index - its position.
 * @param {boolean} [focus=false] - also move the keyboard focus to it.
 */
export function setActive(s, index, focus = false) {
  s.activeIndex = Math.max(0, Math.min(index, s.total - 1));
  if (focus) {
    scrollToIndex(s, s.activeIndex);
  }
  syncTabStop(s);
  if (focus) {
    cellAt(s, s.activeIndex)?.focus({ preventScroll: true });
  }
}

/**
 * Select a range of images (the positions whose page is not read yet are left out).
 * @param {Object} s - the state of the grid.
 * @param {number} from - first position.
 * @param {number} to - last position (may be before `from`).
 * @param {boolean} keep - keep what is already selected.
 */
function selectRange(s, from, to, keep) {
  if (!keep) {
    s.selected.clear();
  }
  for (let i = Math.min(from, to); i <= Math.max(from, to); i += 1) {
    if (s.images[i]) {
      s.selected.add(s.images[i].id);
    }
  }
}

/**
 * Toggle one image.
 * @param {Object} s - the state of the grid.
 * @param {number} index - its position.
 */
function toggle(s, index) {
  const id = s.images[index]?.id;
  if (id === undefined) {
    return;
  }
  if (s.selected.has(id)) {
    s.selected.delete(id);
  } else {
    s.selected.add(id);
  }
  s.anchor = index;
}

/**
 * Select every image read so far, or the images given (the ones not read yet show as selected when they come).
 * @param {Object} s - the state of the grid.
 * @param {string[]} [ids] - the images to select; every one read when left out.
 */
export function selectEverything(s, ids = loadedImages(s).map((image) => image.id)) {
  s.selected = new Set(ids);
  paintSelection(s);
}

/**
 * Select every image the filter matches, including the pages not read yet.
 * @param {Object} s - the state of the grid.
 * @returns {Promise<void>} resolves when they are selected (the selection stays as it was when they cannot be read).
 */
export async function selectMatching(s) {
  const ids = await readMatchingIds(s);
  if (ids !== null) {
    selectEverything(s, ids);
  }
}

/**
 * Give the selected images in full: the ones on screen and the ones not read yet (read now), which is what an
 * action on the whole selection needs after "Select all".
 * @param {Object} s - the state of the grid.
 * @returns {Promise<Array<Object>|null>} the images, or null when the list changed or a request failed.
 */
export function readSelected(s) {
  return readSelectedImages(s);
}

/**
 * Clear the selection.
 * @param {Object} s - the state of the grid.
 */
export function clearSelection(s) {
  s.selected.clear();
  paintSelection(s);
}

/**
 * Select on a click: alone, with Ctrl (toggle) or with Shift (range).
 * @param {Object} s - the state of the grid.
 * @param {MouseEvent} event - the click.
 */
export function onGridClick(s, event) {
  const cell = event.target.closest(".thumb");
  if (!cell || cell.classList.contains("is-pending") || event.detail > 1) {  // the second click of a double click only opens the image
    return;
  }
  const index = Number(cell.dataset.index);
  const onCheck = event.target.closest(".thumb-check") !== null;
  if (event.shiftKey) {
    selectRange(s, s.anchor, index, event.ctrlKey || event.metaKey);
  } else if (event.ctrlKey || event.metaKey || onCheck) {
    toggle(s, index);
  } else if (s.clickOpens) {
    setActive(s, index);
    s.onOpen(index);
    return;
  } else if (s.selected.size === 1 && s.selected.has(s.images[index].id)) {
    s.selected.clear();
    s.anchor = index;
  } else {
    s.selected.clear();
    toggle(s, index);
  }
  setActive(s, index);
  paintSelection(s);
}

/**
 * Open the image of a double-clicked box.
 * @param {Object} s - the state of the grid.
 * @param {MouseEvent} event - the double click.
 */
export function onGridDoubleClick(s, event) {
  const cell = event.target.closest(".thumb");
  if (cell && !cell.classList.contains("is-pending")) {
    s.onOpen(Number(cell.dataset.index));
  }
}

/**
 * Make a box that took the focus the one the Tab key lands on.
 * @param {Object} s - the state of the grid.
 * @param {FocusEvent} event - the focus.
 */
export function onGridFocus(s, event) {
  const cell = event.target.closest(".thumb");
  if (cell && Number(cell.dataset.index) !== s.activeIndex) {
    setActive(s, Number(cell.dataset.index));
  }
}

/**
 * Find where a moving key goes.
 * @param {Object} s - the state of the grid.
 * @param {string} key - the key.
 * @param {number} index - the position of the focused box.
 * @returns {number|null} the target position (maybe out of range), or null for a key that does not move.
 */
function keyTarget(s, key, index) {
  const columns = measure(s)?.columns ?? 1;
  const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns, PageUp: -columns * 4, PageDown: columns * 4 }[key];
  if (step !== undefined) {
    return index + step;
  }
  return key === "Home" ? 0 : key === "End" ? s.total - 1 : null;
}

/**
 * Move the focus to a position (reading its page when needed) and extend the selection with Shift.
 * @param {Object} s - the state of the grid.
 * @param {number} target - the position.
 * @param {boolean} shift - Shift is held.
 */
export async function moveTo(s, target, shift) {
  const at = Math.max(0, Math.min(target, s.total - 1));
  await ensureImage(s, at);
  if (shift) {
    selectRange(s, s.anchor, at, false);
    paintSelection(s);
  }
  setActive(s, at, true);
}

/**
 * Move, select and open with the keyboard.
 * @param {Object} s - the state of the grid.
 * @param {KeyboardEvent} event - the key.
 */
export async function onGridKey(s, event) {
  const cell = event.target.closest(".thumb");
  if (!cell || s.total === 0) {
    return;
  }
  const index = Number(cell.dataset.index);
  const target = keyTarget(s, event.key, index);
  if (target !== null) {
    event.preventDefault();
    await moveTo(s, target, event.shiftKey);
  } else if (event.key === " ") {
    event.preventDefault();
    if (event.shiftKey) {
      selectRange(s, s.anchor, index, true);
    } else {
      toggle(s, index);
    }
    paintSelection(s);
  } else if (event.key === "Enter" && s.images[index]) {
    event.preventDefault();
    s.onOpen(index);
  } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a") {
    event.preventDefault();
    if (s.total > s.loaded && s.selected.size >= s.loaded) {
      selectMatching(s);  // the shown ones are all selected already: the next Ctrl+A takes every match
    } else {
      selectEverything(s);
    }
  } else if (event.key === "Escape" && s.selected.size > 0) {
    clearSelection(s);
  }
}
