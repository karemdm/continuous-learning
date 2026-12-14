/**
 * The image grid of the Data page: thumbnails in boxes of a fixed shape (nothing jumps while they load), more
 * pages as the person scrolls (an `IntersectionObserver` plus a visible "Load more" button), selection with the
 * mouse (click, Shift-click for a range, Ctrl or Command-click to add) and with the keyboard (arrows, Home,
 * End, Space, Enter, Ctrl+A), all announced through `aria-selected` on a multi-select listbox.
 *
 * The grid keeps the loaded images in order; the page above it keeps the filters, the count and the buttons
 * and hears every change through `onChange`.
 * @module components/image-grid
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { ALL, filterQuery } from "../shell/image-filter.js";
import { SHAPE_TYPES } from "../shell/types.js";
import { wordsFor } from "./shape-words.js";
import { stateHint, stateIcon, stateOf, stateText } from "./status-mark.js";
import { personChip, personText, suggestionChip, suggestionText } from "./provenance-chip.js";

const PAGE_SIZE = 120;
const REVEAL_PAGE_SIZE = 500;
const PREFETCH_PX = 900;

/** The size of a box (rem) up to which a thumbnail is small: it shows no marks of boxes. */
const SMALL_REM = 6;

/**
 * Tell whether the person asked the system for less motion.
 * @returns {boolean} true when animations should be skipped.
 */
function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Draw (or remove) the class chip of a box: the class colour and name of a labelled image.
 * @param {HTMLElement} cell - the list item.
 * @param {Object} image - the image, with its `label` (or null).
 * @param {Map<string, {name: string, color: string}>} classes - the classes by id.
 * @param {boolean} shaped - the annotation type shown is made of polygons and masks (segmentation).
 */
function paintClass(cell, image, classes, shaped) {
  const item = image.label ? classes.get(image.label.class_id) : undefined;
  cell.querySelector(".thumb-class")?.remove();
  cell.querySelector(".thumb-reference")?.remove();
  cell.querySelector(".thumb-suggest")?.remove();
  cell.querySelector(".thumb-marks")?.remove();
  const reference = item === undefined && image.reference && !image.reference.seen ? image.reference : null;
  // an image kept to measure only has the Reference tag and the dashed frame: its class and level stay hidden
  const guess = item === undefined && reference === null && image.suggestion?.level ? image.suggestion : null;
  cell.classList.toggle("has-suggestion", guess !== null || (reference !== null && Boolean(image.suggestion)));
  cell.classList.toggle("is-reference", reference !== null);
  cell.classList.toggle("is-labeled", item !== undefined);
  cell.style.setProperty("--c", item ? item.color : "transparent");
  cell.querySelector(".thumb-img").alt = item ? `${image.name}, ${personText(item, image.label.source)}` : image.name;
  if (item) {
    cell.append(el("span", { class: "thumb-class" }, personChip(item, { source: image.label.source, extra: "is-mini" })));
  }
  const state = stateOf(image);  // a type of boxes: the same mark as the Label queue
  const marked = state !== "to_label";
  cell.classList.toggle("has-marks", marked);
  if (marked) {
    const boxes = image.boxes ?? 0;
    const said = stateHint(image, wordsFor(shaped));
    cell.append(
      el(
        "span",
        { class: "thumb-marks", title: said },
        stateIcon(state),
        el("span", { class: "thumb-marks-boxes", "aria-hidden": "true" }, icon(shaped ? "polygon" : "box"), el("span", { text: String(boxes) })),
        el("span", { class: "sr-only", text: said }),
      ),
    );
  }
  if (guess) {
    const guessed = guess.level !== "dont_know" ? (classes.get(guess.class_id) ?? null) : null;
    const rejected = (guess.rejected ?? []).map((id) => classes.get(id)).filter(Boolean);
    cell.append(el("span", { class: "thumb-suggest" }, suggestionChip(guessed, guess.level, "is-mini", rejected)));
    cell.querySelector(".thumb-img").alt = `${image.name}, ${suggestionText(guessed, guess.level, rejected)}`;
  }
  if (reference) {
    const shown = reference.class_id ? classes.get(reference.class_id) : undefined;
    const text = shown ? t("ui.data.reference.chip", { name: shown.name }) : t("ui.data.reference.badge");
    cell.append(el("span", { class: "thumb-reference", title: text }, icon("lock"), el("span", { class: "thumb-class-name", text })));
  }
}

/**
 * Say what an image is, as its thumbnail does for a screen reader: the class a person gave it, or Kept to measure,
 * or the suggestion of the model, and for a type of boxes its state (Complete, No object, boxes, ...).
 * @param {Object} image - the image as the API gave it.
 * @param {Map<string, {name: string, color: string}>} classes - the classes by id.
 * @param {boolean} shaped - the annotation type shown is made of polygons and masks.
 * @returns {string} the words, for example "church" or "Suggested: church, Likely"; empty for an image nothing is known about.
 */
export function describeImage(image, classes, shaped) {
  const item = image.label ? classes.get(image.label.class_id) : undefined;
  const reference = item === undefined && image.reference && !image.reference.seen ? image.reference : null;
  const guess = item === undefined && reference === null && image.suggestion?.level ? image.suggestion : null;
  const parts = [];
  if (item) {
    parts.push(personText(item, image.label.source));
  } else if (reference) {
    const shown = reference.class_id ? classes.get(reference.class_id) : undefined;
    parts.push(shown ? t("ui.data.reference.chip", { name: shown.name }) : t("ui.data.reference.badge"));
  } else if (guess) {
    const guessed = guess.level !== "dont_know" ? (classes.get(guess.class_id) ?? null) : null;
    const rejected = (guess.rejected ?? []).map((id) => classes.get(id)).filter(Boolean);
    parts.push(suggestionText(guessed, guess.level, rejected));
  }
  if (stateOf(image) !== "to_label") {
    parts.push(stateText(image, wordsFor(shaped)));
  }
  return parts.join(", ");
}

/**
 * Build the box of one image.
 * @param {Object} image - the image as the API gave it.
 * @param {number} index - its position in the grid.
 * @param {Map<string, {name: string, color: string}>} classes - the classes by id (for the class chip).
 * @param {boolean} shaped - the annotation type shown is segmentation.
 * @returns {HTMLElement} the list item.
 */
function buildCell(image, index, classes, shaped) {
  const picture = el("img", {
    class: "thumb-img",
    src: `/api/images/${image.id}/thumb`,
    alt: image.name,
    loading: "lazy",
    decoding: "async",
    draggable: "false",
  });
  picture.addEventListener("error", () => picture.closest(".thumb")?.classList.add("is-broken"));
  const cell = el(
    "li",
    {
      class: "thumb",
      role: "option",
      "aria-selected": "false",
      tabindex: "-1",
      "data-id": image.id,
      "data-index": String(index),
      title: image.name,
    },
    picture,
    el("span", { class: "thumb-broken", "aria-hidden": "true" }, icon("image")),
    el("span", { class: "thumb-check", "aria-hidden": "true" }, icon("check")),
    el("span", { class: "thumb-name", "aria-hidden": "true", text: image.name }),
  );
  paintClass(cell, image, classes, shaped);
  return cell;
}

/**
 * Create the grid.
 * @param {Object} options - how the grid works.
 * @param {string} options.projectId - the project whose images are shown.
 * @param {Object<string, string|string[]>} [options.scope] - extra query parameters of the images list: the annotation
 *   `type` whose labels are shown and, to narrow the grid, `task`, `job` and `tag` (a list goes as repeated keys).
 * @param {Array<{id: string, name: string, color: string}>} [options.classes] - its classes, so a labelled image
 *   shows its class colour and name.
 * @param {AbortSignal} options.signal - aborting it stops the loading and the observer.
 * @param {Function} options.onChange - called with `{total, loaded, selected, hasMore, loading, failed}` on a change.
 * @param {Function} options.onOpen - called with the index of an image to show large (Enter, double click).
 * @param {Function} [options.decorate] - called with each tile and its image once it is built (the tag chip).
 * @param {boolean} [options.clickOpens] - a plain click opens the image (as a double click does) instead of
 *   selecting it; its check box, Ctrl, Shift and Space still select.
 * @returns {Object} the grid: `element`, `reload`, `loadMore`, `setScope`, `markNew`, `selectedIds`, `selectedImages`, `selectAll`,
 *   `clearSelection`, `removeIds`, `setLabels`, `setClasses`, `imageAt`, `activeIndex`, `focusIndex`, `setSize`, `refresh`, `state`.
 */
export function createImageGrid({ projectId, scope = {}, classes = [], signal, onChange, onOpen, decorate = null, clickOpens = false }) {
  const s = createState(projectId, scope, classes, signal, onChange, onOpen);
  s.decorate = decorate;
  s.clickOpens = clickOpens;
  const observer = new IntersectionObserver((entries) => entries.some((entry) => entry.isIntersecting) && loadIfNear(s), { rootMargin: `${PREFETCH_PX}px` });
  observer.observe(s.sentinel);
  signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  // a jump to the very end (End key, dragging the scroll bar) can pass without the observer seeing a change
  window.addEventListener("scroll", () => loadIfNear(s), { passive: true, signal });
  s.list.addEventListener("click", (event) => onGridClick(s, event));
  s.list.addEventListener("dblclick", (event) => onGridDoubleClick(s, event));
  s.list.addEventListener("focusin", (event) => onGridFocus(s, event));
  s.list.addEventListener("keydown", (event) => onGridKey(s, event));
  return {
    element: s.element,
    state: () => gridState(s),
    reload: (state = s.filter, fromIndex = Infinity) => reload(s, state, fromIndex),
    loadMore: (size = PAGE_SIZE) => loadMore(s, size),
    setScope: (next) => setScope(s, next),
    markNew: (index, scroll) => markNew(s, index, scroll),
    selectedIds: () => [...s.selected],
    selectedImages: () => s.images.filter((image) => s.selected.has(image.id)),
    setLabels: (ids, label) => setLabels(s, ids, label),
    setClasses: (next) => setClasses(s, next),
    selectAll: (ids) => selectEverything(s, ids),
    clearSelection: () => clearSelection(s),
    removeIds: (ids) => removeIds(s, ids),
    imageAt: (index) => s.images[index] ?? null,
    activeIndex: () => s.activeIndex,
    focusIndex: (index) => focusIndex(s, index),
    setSize: (rem) => setSize(s, rem),
    refresh: () => refresh(s),
  };
}

/**
 * Make the state of the grid and its elements.
 * @param {string} projectId - the project whose images are shown.
 * @param {Object<string, string>} scope - extra query parameters of the images list.
 * @param {Array<{id: string, name: string, color: string}>} classes - its classes.
 * @param {AbortSignal} signal - aborting it stops the loading and the observer.
 * @param {Function} onChange - called when the numbers change.
 * @param {Function} onOpen - called with the index of an image to show large.
 * @returns {Object} the state: `newFrom` is the first position marked as new and `anchor` the start of a Shift range.
 */
function createState(projectId, scope, classes, signal, onChange, onOpen) {
  const s = { projectId, scope, signal, onChange, onOpen, classes: new Map(classes.map((item) => [item.id, item])), selected: new Set() };
  Object.assign(s, { images: [], total: 0, filter: ALL, loading: false, failed: false, generation: 0, activeIndex: 0, anchor: 0, newFrom: Infinity });
  s.list = el("ul", { class: "grid", role: "listbox", "aria-multiselectable": "true", "aria-label": t("ui.data.grid.label") });
  s.status = el("p", { class: "muted grid-status", role: "status" });
  s.retry = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => loadMore(s) });
  s.more = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => loadMore(s) });
  s.sentinel = el("div", { class: "grid-sentinel", "aria-hidden": "true" });
  s.element = el("div", { class: "grid-wrap" }, s.list, el("div", { class: "grid-foot" }, s.status, s.retry, s.more), s.sentinel);
  return s;
}

/**
 * Tell whether the server has more images than are loaded.
 * @param {Object} s - the state of the grid.
 * @returns {boolean} true when there is more to load.
 */
function hasMore(s) {
  return s.images.length < s.total;
}

/**
 * Give the grid state, for the page.
 * @param {Object} s - the state of the grid.
 * @returns {{total: number, loaded: number, selected: number, hasMore: boolean, loading: boolean, failed: boolean}} the same as `onChange` gets.
 */
function gridState(s) {
  return { total: s.total, loaded: s.images.length, selected: s.selected.size, hasMore: hasMore(s), loading: s.loading, failed: s.failed };
}

/**
 * Tell the page that the grid changed.
 * @param {Object} s - the state of the grid.
 */
function notify(s) {
  s.onChange(gridState(s));
}

/**
 * Repaint the texts of the foot (the buttons and the status line).
 * @param {Object} s - the state of the grid.
 */
function paintFoot(s) {
  s.list.setAttribute("aria-label", t("ui.data.grid.label"));
  s.more.textContent = t("ui.data.grid.load_more");
  s.retry.textContent = t("ui.retry");
  s.more.hidden = !hasMore(s) || s.loading || s.failed;
  s.retry.hidden = !s.failed;
  s.status.textContent = s.failed ? t("ui.data.grid.failed") : s.loading ? t("ui.loading") : "";
  for (const cell of s.list.children) {
    cell.querySelector(".thumb-new")?.replaceChildren(t("ui.data.grid.new"));
  }
}

/**
 * Show the selection on the boxes.
 * @param {Object} s - the state of the grid.
 */
function paintSelection(s) {
  for (const cell of s.list.children) {
    cell.setAttribute("aria-selected", String(s.selected.has(cell.dataset.id)));
  }
  notify(s);
}

/**
 * Make one box the one the Tab key lands on.
 * @param {Object} s - the state of the grid.
 * @param {number} index - its position.
 * @param {boolean} [focus=false] - also move the keyboard focus to it.
 */
function setActive(s, index, focus = false) {
  const next = Math.max(0, Math.min(index, s.images.length - 1));
  s.list.children[s.activeIndex]?.setAttribute("tabindex", "-1");
  s.activeIndex = next;
  const cell = s.list.children[next];
  if (cell) {
    cell.setAttribute("tabindex", "0");
    if (focus) {
      cell.focus();
    }
  }
}

/**
 * Mark a box as new.
 * @param {HTMLElement} cell - the box.
 */
function markCell(cell) {
  cell.classList.add("is-new");
  cell.append(el("span", { class: "thumb-new", text: t("ui.data.grid.new") }));
}

/**
 * Add images to the end of the grid.
 * @param {Object} s - the state of the grid.
 * @param {Object[]} page - the images to add.
 */
function append(s, page) {
  const fragment = document.createDocumentFragment();
  for (const image of page) {
    const cell = buildCell(image, s.images.length, s.classes, SHAPE_TYPES.has(s.scope.type));
    cell.setAttribute("aria-selected", String(s.selected.has(image.id)));
    s.decorate?.(cell, image);
    if (s.images.length >= s.newFrom) {
      markCell(cell);
    }
    s.images.push(image);
    fragment.append(cell);
  }
  s.list.append(fragment);
  if (s.list.children.length === page.length) {
    setActive(s, 0);
  }
}

/**
 * Ask the server for the next page and add it.
 * @param {Object} s - the state of the grid.
 * @param {number} [size] - how many images to ask for.
 * @returns {Promise<boolean>} true when something was added.
 */
async function loadMore(s, size = PAGE_SIZE) {
  if (s.loading || s.signal.aborted || (s.images.length > 0 && !hasMore(s))) {
    return false;
  }
  s.loading = true;
  s.failed = false;
  paintFoot(s);
  notify(s);
  const mine = s.generation;
  try {
    const extra = new URLSearchParams(Object.entries(s.scope).flatMap(([key, value]) => [value].flat().map((one) => [key, one]))).toString();
    const path = `/api/projects/${s.projectId}/images?offset=${s.images.length}&limit=${size}&${filterQuery(s.filter)}${extra ? `&${extra}` : ""}`;
    const data = await api(path, { quiet: true });
    if (mine !== s.generation || s.signal.aborted) {
      return false;
    }
    s.total = data.items.length === 0 ? s.images.length : data.total;
    append(s, data.items);
    if (data.items.length > 0) {
      window.setTimeout(() => loadIfNear(s), 0);  // the end may still be near the screen (an observer only fires on a change)
    }
    return data.items.length > 0;
  } catch (error) {
    if (mine === s.generation) {
      s.failed = true;
    }
    return false;
  } finally {
    if (mine === s.generation) {
      s.loading = false;
      paintFoot(s);
      notify(s);
    }
  }
}

/**
 * Load the next page when the end of the grid is near the screen.
 * @param {Object} s - the state of the grid.
 */
function loadIfNear(s) {
  if (!s.loading && !s.failed && hasMore(s) && !s.signal.aborted && s.sentinel.getBoundingClientRect().top < window.innerHeight + PREFETCH_PX) {
    loadMore(s);
  }
}

/**
 * Select a range of images.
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
    s.selected.add(s.images[i].id);
  }
}

/**
 * Toggle one image.
 * @param {Object} s - the state of the grid.
 * @param {number} index - its position.
 */
function toggle(s, index) {
  const id = s.images[index].id;
  if (s.selected.has(id)) {
    s.selected.delete(id);
  } else {
    s.selected.add(id);
  }
  s.anchor = index;
}

/**
 * Select every loaded image, or the images given (the ones not loaded yet show as selected when they come).
 * @param {Object} s - the state of the grid.
 * @param {string[]} [ids] - the images to select; every loaded one when left out.
 */
function selectEverything(s, ids = s.images.map((image) => image.id)) {
  s.selected = new Set(ids);
  paintSelection(s);
}

/**
 * Clear the selection.
 * @param {Object} s - the state of the grid.
 */
function clearSelection(s) {
  s.selected.clear();
  paintSelection(s);
}

/**
 * Select on a click: alone, with Ctrl (toggle) or with Shift (range).
 * @param {Object} s - the state of the grid.
 * @param {MouseEvent} event - the click.
 */
function onGridClick(s, event) {
  const cell = event.target.closest(".thumb");
  if (!cell || event.detail > 1) {  // the second click of a double click only opens the image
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
function onGridDoubleClick(s, event) {
  const cell = event.target.closest(".thumb");
  if (cell) {
    s.onOpen(Number(cell.dataset.index));
  }
}

/**
 * Make a box that took the focus the one the Tab key lands on.
 * @param {Object} s - the state of the grid.
 * @param {FocusEvent} event - the focus.
 */
function onGridFocus(s, event) {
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
  const columns = Math.max(1, getComputedStyle(s.list).gridTemplateColumns.split(" ").length);  // as the browser resolves the CSS grid
  const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns, PageUp: -columns * 4, PageDown: columns * 4 }[key];
  if (step !== undefined) {
    return index + step;
  }
  return key === "Home" ? 0 : key === "End" ? s.images.length - 1 : null;
}

/**
 * Move the focus to a position, loading the next page past the end and extending the selection with Shift.
 * @param {Object} s - the state of the grid.
 * @param {number} target - the position.
 * @param {boolean} shift - Shift is held.
 */
async function moveTo(s, target, shift) {
  if (target >= s.images.length && hasMore(s)) {
    await loadMore(s);
  }
  const at = Math.max(0, Math.min(target, s.images.length - 1));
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
async function onGridKey(s, event) {
  const cell = event.target.closest(".thumb");
  if (!cell || s.images.length === 0) {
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
  } else if (event.key === "Enter") {
    event.preventDefault();
    s.onOpen(index);
  } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a") {
    event.preventDefault();
    selectEverything(s);
  } else if (event.key === "Escape" && s.selected.size > 0) {
    clearSelection(s);
  }
}

/**
 * Start again from the first page.
 * @param {Object} s - the state of the grid.
 * @param {{kind: string, classIds: string[]}} state - the filter.
 * @param {number} fromIndex - images from this position on are marked as new.
 * @returns {Promise<void>} resolves when the first page is shown (or failed).
 */
async function reload(s, state, fromIndex) {
  s.generation += 1;
  Object.assign(s, { filter: state, images: [], total: 0, activeIndex: 0, anchor: 0, newFrom: fromIndex, loading: false, failed: false });
  s.selected.clear();
  s.list.replaceChildren();
  await loadMore(s);
}

/**
 * Narrow the grid to a part of the project (a task or a job) and start again.
 * @param {Object} s - the state of the grid.
 * @param {Object<string, string>} next - extra query parameters of the images list.
 * @returns {Promise<void>} resolves when the first page is shown (or failed).
 */
function setScope(s, next) {
  s.scope = next;
  return reload(s, s.filter, Infinity);
}

/**
 * Mark the images from a position on as new; with `scroll`, load until the first of them is on the page.
 * @param {Object} s - the state of the grid.
 * @param {number} index - the position of the first new image.
 * @param {boolean} scroll - scroll it into view and focus it.
 * @returns {Promise<void>} resolves when done.
 */
async function markNew(s, index, scroll) {
  s.newFrom = index;
  while (scroll && s.images.length <= index && hasMore(s) && !s.failed) {
    if (!(await loadMore(s, REVEAL_PAGE_SIZE))) {
      break;
    }
  }
  for (const cell of s.list.children) {
    if (Number(cell.dataset.index) >= index && !cell.classList.contains("is-new")) {
      markCell(cell);
    }
  }
  const first = s.list.children[index];
  if (scroll && first) {
    first.scrollIntoView({ block: "center", behavior: reducedMotion() ? "auto" : "smooth" });
    setActive(s, index, true);
  }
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
      paintClass(s.list.children[index], image, s.classes, SHAPE_TYPES.has(s.scope.type));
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
 * Take images out of the grid (after they were removed from the project).
 * @param {Object} s - the state of the grid.
 * @param {string[]} ids - the ids removed.
 */
function removeIds(s, ids) {
  const gone = new Set(ids);
  const kept = s.images.filter((image) => !gone.has(image.id));
  s.total = Math.max(kept.length, s.total - gone.size);
  for (const id of gone) {
    s.selected.delete(id);
  }
  s.list.replaceChildren();
  s.images = [];
  append(s, kept);
  s.activeIndex = Math.min(s.activeIndex, Math.max(0, s.images.length - 1));
  setActive(s, s.activeIndex);
  paintFoot(s);
  notify(s);
  if (hasMore(s) && s.images.length < PAGE_SIZE / 2) {
    loadMore(s);
  }
}

/**
 * Put the keyboard focus on an image.
 * @param {Object} s - the state of the grid.
 * @param {number} index - its position.
 */
function focusIndex(s, index) {
  setActive(s, index, true);
  s.list.children[index]?.scrollIntoView({ block: "nearest" });
}

/**
 * Set the size of the boxes.
 * @param {Object} s - the state of the grid.
 * @param {number} rem - the minimum width of a box in rem.
 */
function setSize(s, rem) {
  s.list.style.setProperty("--thumb", `${rem}rem`);
  s.list.classList.toggle("is-small", rem <= SMALL_REM);  // the small size carries no marks
}

/**
 * Write the texts again (after a language change): the foot, and the texts of every loaded box (its class
 * chip, reference badge and suggestion), drawn from the images in the same order as the boxes.
 * @param {Object} s - the state of the grid.
 */
function refresh(s) {
  paintFoot(s);
  s.images.forEach((image, index) => {
    if (s.list.children[index]) {
      paintClass(s.list.children[index], image, s.classes, SHAPE_TYPES.has(s.scope.type));
    }
  });
}
