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
import { stateIcon, stateOf, stateText } from "./status-mark.js";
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
    const said = stateText(image, wordsFor(shaped));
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
 * @param {Object<string, string>} [options.scope] - extra query parameters of the images list: the annotation `type` whose
 *   labels are shown and, to narrow the grid, `task` and `job`.
 * @param {Array<{id: string, name: string, color: string}>} [options.classes] - its classes, so a labelled image
 *   shows its class colour and name.
 * @param {AbortSignal} options.signal - aborting it stops the loading and the observer.
 * @param {Function} options.onChange - called with `{total, loaded, selected, hasMore, loading, failed}` whenever
 *   one of them changes.
 * @param {Function} options.onOpen - called with the index of an image to show large (Enter, double click).
 * @returns {Object} the grid: `element`, `reload`, `loadMore`, `setScope`, `markNew`, `selectedIds`, `selectedImages`, `selectAll`,
 *   `clearSelection`, `removeIds`, `setLabels`, `setClasses`, `imageAt`, `activeIndex`, `focusIndex`, `setSize`, `refresh`, `state`.
 */
export function createImageGrid({ projectId, scope: initialScope = {}, classes: initialClasses = [], signal, onChange, onOpen }) {
  let scope = initialScope;
  const isShaped = () => SHAPE_TYPES.has(scope.type);  // segmentation: the marks say shapes, not boxes
  /** @type {Object[]} */
  let images = [];
  let total = 0;
  let filter = ALL;
  const classes = new Map(initialClasses.map((item) => [item.id, item]));
  let loading = false;
  let failed = false;
  let generation = 0;
  let activeIndex = 0;
  let anchor = 0;
  let newFrom = Infinity;
  const selected = new Set();

  const list = el("ul", { class: "grid", role: "listbox", "aria-multiselectable": "true", "aria-label": t("ui.data.grid.label") });
  const status = el("p", { class: "muted grid-status", role: "status" });
  const retry = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => loadMore() });
  const more = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => loadMore() });
  const sentinel = el("div", { class: "grid-sentinel", "aria-hidden": "true" });
  const element = el("div", { class: "grid-wrap" }, list, el("div", { class: "grid-foot" }, status, retry, more), sentinel);

  const hasMore = () => images.length < total;
  const cells = () => list.children;
  const notify = () =>
    onChange({ total, loaded: images.length, selected: selected.size, hasMore: hasMore(), loading, failed });

  /**
   * Repaint the texts of the foot (the buttons and the status line).
   */
  const paintFoot = () => {
    list.setAttribute("aria-label", t("ui.data.grid.label"));
    more.textContent = t("ui.data.grid.load_more");
    retry.textContent = t("ui.retry");
    more.hidden = !hasMore() || loading || failed;
    retry.hidden = !failed;
    status.textContent = failed ? t("ui.data.grid.failed") : loading ? t("ui.loading") : "";
    for (const cell of cells()) {
      cell.querySelector(".thumb-new")?.replaceChildren(t("ui.data.grid.new"));
    }
  };

  /**
   * Show the selection on the boxes.
   */
  const paintSelection = () => {
    for (const cell of cells()) {
      cell.setAttribute("aria-selected", String(selected.has(cell.dataset.id)));
    }
    notify();
  };

  /**
   * Make one box the one the Tab key lands on.
   * @param {number} index - its position.
   * @param {boolean} [focus=false] - also move the keyboard focus to it.
   */
  const setActive = (index, focus = false) => {
    const next = Math.max(0, Math.min(index, images.length - 1));
    cells()[activeIndex]?.setAttribute("tabindex", "-1");
    activeIndex = next;
    const cell = cells()[next];
    if (cell) {
      cell.setAttribute("tabindex", "0");
      if (focus) {
        cell.focus();
      }
    }
  };

  /**
   * Add images to the end of the grid.
   * @param {Object[]} page - the images to add.
   */
  const append = (page) => {
    const fragment = document.createDocumentFragment();
    for (const image of page) {
      const cell = buildCell(image, images.length, classes, isShaped());
      cell.setAttribute("aria-selected", String(selected.has(image.id)));
      if (images.length >= newFrom) {
        cell.classList.add("is-new");
        cell.append(el("span", { class: "thumb-new", text: t("ui.data.grid.new") }));
      }
      images.push(image);
      fragment.append(cell);
    }
    list.append(fragment);
    if (cells().length === page.length) {
      setActive(0);
    }
  };

  /**
   * Ask the server for the next page and add it.
   * @param {number} [size] - how many images to ask for.
   * @returns {Promise<boolean>} true when something was added.
   */
  async function loadMore(size = PAGE_SIZE) {
    if (loading || signal.aborted || (images.length > 0 && !hasMore())) {
      return false;
    }
    loading = true;
    failed = false;
    paintFoot();
    notify();
    const mine = generation;
    try {
      const extra = new URLSearchParams(scope).toString();
      const path = `/api/projects/${projectId}/images?offset=${images.length}&limit=${size}&${filterQuery(filter)}${extra ? `&${extra}` : ""}`;
      const data = await api(path, { quiet: true });
      if (mine !== generation || signal.aborted) {
        return false;
      }
      total = data.total;
      if (data.items.length === 0) {
        total = images.length;
      }
      append(data.items);
      if (data.items.length > 0) {
        window.setTimeout(loadIfNear, 0);  // the end may still be near the screen (an observer only fires on a change)
      }
      return data.items.length > 0;
    } catch (error) {
      if (mine === generation) {
        failed = true;
      }
      return false;
    } finally {
      if (mine === generation) {
        loading = false;
        paintFoot();
        notify();
      }
    }
  }

  /**
   * Load the next page when the end of the grid is near the screen.
   */
  function loadIfNear() {
    if (!loading && !failed && hasMore() && !signal.aborted && sentinel.getBoundingClientRect().top < window.innerHeight + PREFETCH_PX) {
      loadMore();
    }
  }

  const observer = new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) {
      loadIfNear();
    }
  }, { rootMargin: `${PREFETCH_PX}px` });
  observer.observe(sentinel);
  signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  // a jump to the very end (End key, dragging the scroll bar) can pass without the observer seeing a change
  window.addEventListener("scroll", loadIfNear, { passive: true, signal });

  /**
   * Select a range of images.
   * @param {number} from - first position.
   * @param {number} to - last position (may be before `from`).
   * @param {boolean} keep - keep what is already selected.
   */
  const selectRange = (from, to, keep) => {
    if (!keep) {
      selected.clear();
    }
    for (let i = Math.min(from, to); i <= Math.max(from, to); i += 1) {
      selected.add(images[i].id);
    }
  };

  /**
   * Toggle one image.
   * @param {number} index - its position.
   */
  const toggle = (index) => {
    const id = images[index].id;
    if (selected.has(id)) {
      selected.delete(id);
    } else {
      selected.add(id);
    }
    anchor = index;
  };

  list.addEventListener("click", (event) => {
    const cell = event.target.closest(".thumb");
    if (!cell || event.detail > 1) {  // the second click of a double click only opens the image
      return;
    }
    const index = Number(cell.dataset.index);
    const onCheck = event.target.closest(".thumb-check") !== null;
    if (event.shiftKey) {
      selectRange(anchor, index, event.ctrlKey || event.metaKey);
    } else if (event.ctrlKey || event.metaKey || onCheck) {
      toggle(index);
    } else if (selected.size === 1 && selected.has(images[index].id)) {
      selected.clear();
      anchor = index;
    } else {
      selected.clear();
      toggle(index);
    }
    setActive(index);
    paintSelection();
  });
  list.addEventListener("dblclick", (event) => {
    const cell = event.target.closest(".thumb");
    if (cell) {
      onOpen(Number(cell.dataset.index));
    }
  });
  list.addEventListener("focusin", (event) => {
    const cell = event.target.closest(".thumb");
    if (cell && Number(cell.dataset.index) !== activeIndex) {
      setActive(Number(cell.dataset.index));
    }
  });

  /**
   * Count the boxes in a row (the browser resolves the columns of the CSS grid).
   * @returns {number} the columns, at least 1.
   */
  const columns = () => Math.max(1, getComputedStyle(list).gridTemplateColumns.split(" ").length);

  list.addEventListener("keydown", async (event) => {
    const cell = event.target.closest(".thumb");
    if (!cell || images.length === 0) {
      return;
    }
    const index = Number(cell.dataset.index);
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns(), ArrowDown: columns(), PageUp: -columns() * 4, PageDown: columns() * 4 }[event.key];
    let target = null;
    if (step !== undefined) {
      target = index + step;
    } else if (event.key === "Home") {
      target = 0;
    } else if (event.key === "End") {
      target = images.length - 1;
    }
    if (target !== null) {
      event.preventDefault();
      if (target >= images.length && hasMore()) {
        await loadMore();
      }
      target = Math.max(0, Math.min(target, images.length - 1));
      if (event.shiftKey) {
        selectRange(anchor, target, false);
        paintSelection();
      }
      setActive(target, true);
    } else if (event.key === " ") {
      event.preventDefault();
      if (event.shiftKey) {
        selectRange(anchor, index, true);
      } else {
        toggle(index);
      }
      paintSelection();
    } else if (event.key === "Enter") {
      event.preventDefault();
      onOpen(index);
    } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a") {
      event.preventDefault();
      selectEverything();
    } else if (event.key === "Escape" && selected.size > 0) {
      selected.clear();
      paintSelection();
    }
  });

  /**
   * Select every loaded image.
   */
  function selectEverything() {
    selectRange(0, images.length - 1, false);
    paintSelection();
  }

  return {
    element,
    /**
     * The grid state, for the page.
     * @returns {{total: number, loaded: number, selected: number, hasMore: boolean, loading: boolean, failed: boolean}} the same as `onChange` gets.
     */
    state: () => ({ total, loaded: images.length, selected: selected.size, hasMore: hasMore(), loading, failed }),
    /**
     * Start again from the first page.
     * @param {{kind: string, classIds: string[]}} [state] - the filter (default: the current one).
     * @param {number} [fromIndex=Infinity] - images from this position on are marked as new.
     * @returns {Promise<void>} resolves when the first page is shown (or failed).
     */
    async reload(state = filter, fromIndex = Infinity) {
      generation += 1;
      filter = state;
      images = [];
      total = 0;
      activeIndex = 0;
      anchor = 0;
      newFrom = fromIndex;
      loading = false;
      failed = false;
      selected.clear();
      list.replaceChildren();
      await loadMore();
    },
    loadMore,
    /**
     * Narrow the grid to a part of the project (a task or a job) and start again.
     * @param {Object<string, string>} next - extra query parameters of the images list.
     * @returns {Promise<void>} resolves when the first page is shown (or failed).
     */
    setScope(next) {
      scope = next;
      return this.reload(filter);
    },
    /**
     * Mark the images from a position on as new; with `scroll`, load until the first of them is on the page.
     * @param {number} index - the position of the first new image.
     * @param {boolean} scroll - scroll it into view and focus it.
     * @returns {Promise<void>} resolves when done.
     */
    async markNew(index, scroll) {
      newFrom = index;
      while (scroll && images.length <= index && hasMore() && !failed) {
        if (!(await loadMore(REVEAL_PAGE_SIZE))) {
          break;
        }
      }
      for (const cell of cells()) {
        if (Number(cell.dataset.index) >= index && !cell.classList.contains("is-new")) {
          cell.classList.add("is-new");
          cell.append(el("span", { class: "thumb-new", text: t("ui.data.grid.new") }));
        }
      }
      const first = cells()[index];
      if (scroll && first) {
        first.scrollIntoView({ block: "center", behavior: reducedMotion() ? "auto" : "smooth" });
        setActive(index, true);
      }
    },
    selectedIds: () => [...selected],
    selectedImages: () => images.filter((image) => selected.has(image.id)),
    /**
     * Show a new label on images (after a batch label), without asking the server again.
     * @param {string[]} ids - the image ids.
     * @param {{class_id: string, source: string, rev: number}|null} label - the label, or null for none.
     */
    setLabels(ids, label) {
      const wanted = new Set(ids);
      images.forEach((image, index) => {
        if (wanted.has(image.id)) {
          image.label = label;
          if (label && image.reference) {
            image.reference = { ...image.reference, seen: true };  // a person labelled it: it left the evaluation
          }
          paintClass(cells()[index], image, classes, isShaped());
        }
      });
    },
    /**
     * Give the grid the classes of the project again (after an import created some). The chips are drawn the next time
     * the images are loaded.
     * @param {Array<{id: string, name: string, color: string}>} next - the classes.
     */
    setClasses(next) {
      classes.clear();
      for (const item of next) {
        classes.set(item.id, item);
      }
    },
    selectAll: selectEverything,
    /**
     * Clear the selection.
     */
    clearSelection() {
      selected.clear();
      paintSelection();
    },
    /**
     * Take images out of the grid (after they were removed from the project).
     * @param {string[]} ids - the ids removed.
     */
    removeIds(ids) {
      const gone = new Set(ids);
      images = images.filter((image) => !gone.has(image.id));
      total = Math.max(images.length, total - gone.size);
      for (const id of gone) {
        selected.delete(id);
      }
      list.replaceChildren();
      const kept = images;
      images = [];
      append(kept);
      activeIndex = Math.min(activeIndex, Math.max(0, images.length - 1));
      setActive(activeIndex);
      paintFoot();
      notify();
      if (hasMore() && images.length < PAGE_SIZE / 2) {
        loadMore();
      }
    },
    imageAt: (index) => images[index] ?? null,
    activeIndex: () => activeIndex,
    /**
     * Put the keyboard focus on an image.
     * @param {number} index - its position.
     */
    focusIndex(index) {
      setActive(index, true);
      cells()[index]?.scrollIntoView({ block: "nearest" });
    },
    /**
     * Set the size of the boxes.
     * @param {number} rem - the minimum width of a box in rem.
     */
    setSize(rem) {
      list.style.setProperty("--thumb", `${rem}rem`);
      list.classList.toggle("is-small", rem <= SMALL_REM);  // the small size carries no marks
    },
    /**
     * Write the texts again (after a language change): the foot, and the texts of every loaded box (its class
     * chip, reference badge and suggestion), drawn from the images in the same order as the boxes.
     */
    refresh() {
      paintFoot();
      images.forEach((image, index) => {
        if (cells()[index]) {
          paintClass(cells()[index], image, classes, isShaped());
        }
      });
    },
  };
}
