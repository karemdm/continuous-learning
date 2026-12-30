/**
 * The image grid of Data and of the selection of the map: thumbnails in boxes of a fixed shape (nothing jumps while
 * they load), read from the server by pages as their rows near the screen. Only the rows on screen are in the page
 * (a virtual list, so tens of thousands of images scroll as lightly as a hundred); a bar above the grid jumps to a
 * position. Selection with the mouse (click, Shift-click for a range, Ctrl or Command-click to add) and with the
 * keyboard (arrows, Home, End, Space, Enter, Ctrl+A), all announced through `aria-selected` on a multi-select
 * listbox whose options say their position in the whole list.
 *
 * The page above the grid keeps the filters, the count and the buttons and hears every change through `onChange`.
 * The tiles are built in `grid/grid-cells.js`, the window of rows and the pages in `grid/grid-window.js`, the
 * selection and the keys in `grid/grid-keys.js`.
 * @module components/image-grid
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { ALL } from "../shell/image-filter.js";
import { SHAPE_TYPES } from "../shell/types.js";
import { markCell, paintClass } from "./grid/grid-cells.js";
import { readTileScore } from "./grid/grid-score.js";
import { clearSelection, loadedImages, moveTo, onGridClick, onGridDoubleClick, onGridFocus, onGridKey, readSelected, selectEverything, selectMatching, setActive } from "./grid/grid-keys.js";
import { PAGE_SIZE, cellAt, draw, ensureImage, isNewImage, loadPage, readAgain, readShownAgain, schedule, scrollToIndex } from "./grid/grid-window.js";

/** The size of a box (rem) up to which a thumbnail is small: it shows no marks of boxes. */
const SMALL_REM = 6;

/**
 * Create the grid.
 * @param {Object} options - how the grid works.
 * @param {string} options.projectId - the project whose images are shown.
 * @param {Object<string, string|string[]>} [options.scope] - extra query parameters of the images list: the annotation
 *   `type` whose labels are shown and, to narrow the grid, `task`, `job` and `tag` (a list goes as repeated keys).
 * @param {Array<{id: string, name: string, color: string}>} [options.classes] - its classes, so a labelled image
 *   shows its class colour and name.
 * @param {AbortSignal} options.signal - aborting it stops the loading and the listeners.
 * @param {Function} options.onChange - called with `{total, loaded, selected, hasMore, loading, failed}` on a change.
 * @param {Function} options.onOpen - called with the index of an image to show large (Enter, double click).
 * @param {Function} [options.decorate] - called with each tile and its image once it is built (the tag chip).
 * @param {boolean} [options.clickOpens] - a plain click opens the image (as a double click does) instead of
 *   selecting it; its check box, Ctrl, Shift and Space still select.
 * @returns {Object} the grid: `element`, `jump` (the bar that jumps to a position, above the grid until the page
 *   places it elsewhere), `reload`, `loadAt`, `setScope`, `markNew`, `selectedIds`, `selectedImages`,
 *   `readSelected`, `loadedImages`, `indexOf`, `selectAll`, `selectMatching`, `clearSelection`, `removeIds`, `setLabels`, `setClasses`, `imageAt`,
 *   `readAgain`,
 *   `activeIndex`, `focusIndex`, `setSize`, `refresh`, `state`.
 */
export function createImageGrid({ projectId, scope = {}, classes = [], signal, onChange, onOpen, decorate = null, clickOpens = false }) {
  const s = createState(projectId, scope, classes, signal, onChange, onOpen);
  s.decorate = decorate;
  s.clickOpens = clickOpens;
  listen(s);
  return {
    element: s.element,
    jump: s.jump.element,
    state: () => gridState(s),
    reload: (state = s.filter) => reload(s, state),
    loadAt: async (index) => (await ensureImage(s, index)) !== null,
    setScope: (next) => setScope(s, next),
    markNew: (since, scroll) => markNew(s, since, scroll),
    selectedIds: () => [...s.selected],
    selectedImages: () => loadedImages(s).filter((image) => s.selected.has(image.id)),
    readSelected: () => readSelected(s),
    loadedImages: () => loadedImages(s),
    indexOf: (id) => s.images.findIndex((image) => image?.id === id),
    setLabels: (ids, label) => setLabels(s, ids, label),
    setClasses: (next) => setClasses(s, next),
    selectAll: (ids) => selectEverything(s, ids),
    selectMatching: () => selectMatching(s),
    clearSelection: () => clearSelection(s),
    removeIds: (ids) => removeIds(s, ids),
    imageAt: (index) => s.images[index] ?? null,
    readAgain: (index) => readAgain(s, index),
    activeIndex: () => s.activeIndex,
    focusIndex: (index) => setActive(s, index, true),
    reveal: (index) => reveal(s, index),
    setSize: (rem) => setSize(s, rem),
    refresh: () => refresh(s),
  };
}

/**
 * Make the state of the grid and its elements.
 * @param {string} projectId - the project whose images are shown.
 * @param {Object<string, string>} scope - extra query parameters of the images list.
 * @param {Array<{id: string, name: string, color: string}>} classes - its classes.
 * @param {AbortSignal} signal - aborting it stops the loading and the listeners.
 * @param {Function} onChange - called when the numbers change.
 * @param {Function} onOpen - called with the index of an image to show large.
 * @returns {Object} the state: `images` holds the images read by position (the pages not read are holes), `pages`
 *   the state of each page, `drawn` the positions in the page, `newSince` the time from which an added image is
 *   new (null: none is) and
 *   `anchor` the start of a Shift range.
 */
function createState(projectId, scope, classes, signal, onChange, onOpen) {
  const s = { projectId, scope, signal, onChange, onOpen, classes: new Map(classes.map((item) => [item.id, item])), selected: new Set() };
  Object.assign(s, { images: [], pages: new Map(), loaded: 0, total: 0, drawn: { from: 0, to: 0 }, frame: 0, pictureTimer: 0, scroller: null });
  Object.assign(s, { filter: ALL, generation: 0, activeIndex: 0, anchor: 0, newSince: null, unreachable: false, changed: () => changed(s) });
  s.list = el("ul", { class: "grid", role: "listbox", "aria-multiselectable": "true", "aria-label": t("ui.data.grid.label") });
  s.status = el("p", { class: "muted grid-status", role: "status" });
  s.retry = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => retry(s) });
  s.jump = createJump(s);
  s.element = el("div", { class: "grid-wrap" }, s.jump.element, s.list, el("div", { class: "grid-foot" }, s.status, s.retry));
  return s;
}

/**
 * Draw the grid, read again the images drawn (a label saved while the tab was hidden) and load again the thumbnails
 * that did not load, when the tab becomes visible (a page opened in a background tab measures a grid with no size,
 * and its lazy thumbnails never started or failed).
 * @param {Object} s - the state of the grid.
 */
function showAgain(s) {
  schedule(s);
  readShownAgain(s);
  for (const picture of s.list.querySelectorAll(".thumb-img")) {
    if (picture.hasAttribute("src") && picture.complete && picture.naturalWidth === 0) {
      picture.closest(".thumb")?.classList.remove("is-broken");
      picture.src = picture.getAttribute("src");
    }
  }
}

/**
 * Hear the scrolls, the size of the screen, the size of the grid, the clicks and the keys.
 * @param {Object} s - the state of the grid.
 */
function listen(s) {
  const { signal } = s;
  document.addEventListener("scroll", () => schedule(s), { capture: true, passive: true, signal });  // the page or a dialog body scrolls
  window.addEventListener("resize", () => schedule(s), { passive: true, signal });
  document.addEventListener("visibilitychange", () => document.visibilityState === "visible" && showAgain(s), { signal });
  let width = 0;
  const resize = new ResizeObserver(() => {
    if (s.list.clientWidth !== width) {
      width = s.list.clientWidth;  // a new width is a new number of boxes per row (or the grid was shown)
      schedule(s);
    }
  });
  resize.observe(s.list);
  signal.addEventListener("abort", () => resize.disconnect(), { once: true });
  s.list.addEventListener("click", (event) => onGridClick(s, event));
  s.list.addEventListener("dblclick", (event) => onGridDoubleClick(s, event));
  s.list.addEventListener("pointerover", (event) => readTileScore(s, event));  // the score of a suggestion chip
  s.list.addEventListener("focusin", (event) => onGridFocus(s, event));
  s.list.addEventListener("keydown", (event) => onGridKey(s, event));
}

/**
 * Build the bar that jumps to a position: "Go to image [n] of 20,000".
 * @param {Object} s - the state of the grid.
 * @returns {{element: HTMLElement, label: HTMLElement, input: HTMLInputElement, of: HTMLElement, go: HTMLElement}} its parts.
 */
function createJump(s) {
  const id = `grid-jump-${Math.random().toString(36).slice(2, 8)}`;
  const parts = {
    label: el("label", { for: id }),
    input: el("input", { type: "number", class: "input grid-jump-input", id, min: "1", step: "1", inputmode: "numeric" }),
    of: el("span", { class: "muted grid-jump-of" }),
    go: el("button", { type: "submit", class: "btn btn-secondary btn-sm" }),
  };
  parts.element = el("form", { class: "grid-jump", novalidate: true, hidden: true }, parts.label, parts.input, parts.of, parts.go);
  parts.element.addEventListener("submit", (event) => {
    event.preventDefault();
    const wanted = Math.round(Number(parts.input.value));
    if (Number.isFinite(wanted) && s.total > 0) {
      moveTo(s, Math.max(1, Math.min(wanted, s.total)) - 1, false);
    }
  });
  return parts;
}

/**
 * Give the grid state, for the page.
 * @param {Object} s - the state of the grid.
 * @returns {{total: number, loaded: number, selected: number, hasMore: boolean, loading: boolean, failed: boolean}} the
 *   same as `onChange` gets (`loaded` counts the images read so far).
 */
function gridState(s) {
  const states = [...s.pages.values()];
  return { total: s.total, loaded: s.loaded, selected: s.selected.size, hasMore: s.loaded < s.total, loading: states.includes("loading"), failed: states.includes("failed") };
}

/**
 * Write the foot and the jump bar again and tell the page that the grid changed.
 * @param {Object} s - the state of the grid.
 */
function changed(s) {
  s.loaded = s.images.reduce((count) => count + 1, 0);  // the holes of the pages not read are skipped
  paintFoot(s);
  s.onChange(gridState(s));
}

/**
 * Repaint the texts of the foot (the status line and Retry) and of the jump bar.
 * @param {Object} s - the state of the grid.
 */
function paintFoot(s) {
  const { loading, failed } = gridState(s);
  s.list.setAttribute("aria-label", t("ui.data.grid.label"));
  s.retry.textContent = t("ui.retry");
  s.retry.hidden = !failed;
  const failure = s.unreachable ? t("ui.error.network") : t("ui.data.grid.failed");
  s.status.textContent = failed ? failure : loading && s.loaded === 0 ? t("ui.loading") : "";
  s.jump.element.hidden = s.total <= PAGE_SIZE;  // a short list needs no jump
  s.jump.label.textContent = t("ui.data.grid.jump");
  s.jump.input.max = String(Math.max(1, s.total));
  s.jump.of.textContent = t("ui.data.grid.jump_of", { total: formatNumber(s.total) });
  s.jump.go.textContent = t("ui.data.grid.jump_go");
  for (const cell of s.list.children) {
    cell.querySelector(".thumb-new")?.replaceChildren(t("ui.data.grid.new"));
  }
}

/**
 * Ask again for the pages that failed and for the thumbnails on screen that did not come.
 * @param {Object} s - the state of the grid.
 */
function retry(s) {
  for (const [page, state] of s.pages) {
    if (state === "failed") {
      loadPage(s, page);
    }
  }
  for (const cell of s.list.querySelectorAll(".thumb.is-broken")) {
    cell.classList.remove("is-broken");
    cell.classList.add("is-loading");
    const picture = cell.querySelector(".thumb-img");
    picture.src = picture.getAttribute("src");  // setting the address again loads the picture again
  }
}

/**
 * Forget what was read and drawn (a new filter or scope, or images removed).
 * @param {Object} s - the state of the grid.
 */
function forget(s) {
  s.generation += 1;
  Object.assign(s, { images: [], pages: new Map(), loaded: 0, total: 0, drawn: { from: 0, to: 0 } });
  s.list.replaceChildren();
  s.list.style.paddingBlock = "";
}

/**
 * Start again from the first page.
 * @param {Object} s - the state of the grid.
 * @param {{kind: string, classIds: string[]}} state - the filter.
 * @returns {Promise<void>} resolves when the first page is shown (or failed).
 */
async function reload(s, state) {
  forget(s);
  Object.assign(s, { filter: state, activeIndex: 0, anchor: 0, newSince: null });
  s.selected.clear();
  await loadPage(s, 0);
}

/**
 * Narrow the grid to a part of the project (a task or a job) and start again.
 * @param {Object} s - the state of the grid.
 * @param {Object<string, string>} next - extra query parameters of the images list.
 * @returns {Promise<void>} resolves when the first page is shown (or failed).
 */
function setScope(s, next) {
  s.scope = next;
  return reload(s, s.filter);
}

/**
 * Mark as new the images added from a time on (an import), in any order or filter of the grid; with `scroll`, bring
 * the first new image read to the middle and focus it.
 * @param {Object} s - the state of the grid.
 * @param {string|null} since - the time the import started (ISO); null marks none.
 * @param {boolean} scroll - scroll the first new image into view and focus it.
 */
function markNew(s, since, scroll) {
  s.newSince = since;
  for (const cell of s.list.children) {
    if (isNewImage(s, s.images[Number(cell.dataset.index)]) && !cell.classList.contains("is-new")) {
      markCell(cell);
    }
  }
  const index = s.images.findIndex((image) => isNewImage(s, image));
  if (scroll && index >= 0) {
    scrollToIndex(s, index, "center");
    setActive(s, index, true);
  }
}

/**
 * Bring a loaded image to the middle of the screen and focus it (an image opened elsewhere, on the way back).
 * @param {Object} s - the state of the grid.
 * @param {number} index - its position.
 */
function reveal(s, index) {
  scrollToIndex(s, index, "center");
  setActive(s, index, true);
}

/**
 * Show a new label on images (after a batch label), without asking the server again.
 * @param {Object} s - the state of the grid.
 * @param {string[]} ids - the image ids.
 * @param {{class_id: string, source: string, rev: number}|null} label - the label, or null for none.
 */
function setLabels(s, ids, label) {
  const wanted = new Set(ids);
  s.images.forEach((image, index) => {
    if (wanted.has(image.id)) {
      image.label = label;
      if (label && image.reference) {
        image.reference = { ...image.reference, seen: true };  // a person labelled it: it left the evaluation
      }
      const cell = cellAt(s, index);
      if (cell) {
        paintClass(cell, image, s.classes, SHAPE_TYPES.has(s.scope.type));
      }
    }
  });
}

/**
 * Give the grid the classes of the project again (after an import created some). The chips are drawn the next time
 * the images are loaded.
 * @param {Object} s - the state of the grid.
 * @param {Array<{id: string, name: string, color: string}>} next - the classes.
 */
function setClasses(s, next) {
  s.classes.clear();
  for (const item of next) {
    s.classes.set(item.id, item);
  }
}

/**
 * Take images out of the grid (after they were removed from the project or left the filter). The images read move
 * up at once; the pages on screen are read again, since the positions after them moved.
 * @param {Object} s - the state of the grid.
 * @param {string[]} ids - the ids removed.
 */
function removeIds(s, ids) {
  const gone = new Set(ids);
  const kept = [];
  let shift = 0;
  s.images.forEach((image, index) => {
    if (gone.has(image.id)) {
      shift += 1;
    } else {
      kept[index - shift] = image;
    }
  });
  const total = Math.max(0, s.total - gone.size);
  for (const id of gone) {
    s.selected.delete(id);
  }
  forget(s);
  Object.assign(s, { images: kept, total });
  s.activeIndex = Math.min(s.activeIndex, Math.max(0, total - 1));
  draw(s);
  changed(s);
}

/**
 * Set the size of the boxes.
 * @param {Object} s - the state of the grid.
 * @param {number} rem - the minimum width of a box in rem.
 */
function setSize(s, rem) {
  s.list.style.setProperty("--thumb", `${rem}rem`);
  s.list.classList.toggle("is-small", rem <= SMALL_REM);  // the small size carries no marks
  s.drawn = { from: 0, to: 0 };  // another number of boxes per row: every box is drawn again
  s.list.replaceChildren();
  schedule(s);
}

/**
 * Write the texts again (after a language change): the foot, the jump bar and the texts of every box drawn (its class
 * chip, reference badge and suggestion).
 * @param {Object} s - the state of the grid.
 */
function refresh(s) {
  paintFoot(s);
  for (const cell of s.list.children) {
    const image = s.images[Number(cell.dataset.index)];
    if (image) {
      paintClass(cell, image, s.classes, SHAPE_TYPES.has(s.scope.type));
    }
  }
}
