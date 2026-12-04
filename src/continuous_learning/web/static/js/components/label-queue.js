/**
 * The queue of the Label screen: a strip of thumbnails (a column on wide screens, a row on phones) with the
 * image being labelled highlighted and each labelled image marked with the colour and the name of its class (or,
 * for boxes, the number of boxes).
 *
 * The list is loaded in pages as the person gets near the end, for the filter chosen (unlabelled first by
 * default) and for the `scope`: extra query parameters of the images list that narrow it to a part of the
 * project (for example the images of one job), so the screen scopes the queue without changing this module. Labelling an image keeps it in the strip with its new mark, so positions never jump under the
 * person's eyes and an undo can go back to it; in the review of suggestions the screen takes a validated image out
 * at once (`remove`) and puts it back at its place on undo or on a failed write (`restore`). Pages are asked from
 * `offset = loaded`, so a list that shrinks on the server as it shrinks here never skips an image, and an image
 * that a page repeats is dropped.
 *
 * In the most useful order ("Most useful first") each image the order ranked carries its reason as an icon in a
 * corner, with the word in its title and in its accessible name: Unsure, Looks new or Adds variety (never a number).
 * @module components/label-queue
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { ALL, filterQuery, matchesStatus } from "../shell/image-filter.js";
import { personChip, personText, suggestionChip, suggestionText } from "./provenance-chip.js";
import { stateIcon, stateOf, stateText } from "./status-mark.js";

const PAGE_SIZE = 200;
const NEAR_END = 30;
const FIND_PAGES = 10;  // pages read past its old position to find the open image again after a reload
/** The icon of each reason of the most useful order (the level icons, and layers for coverage). */
export const REASON_ICONS = { unsure: "warning", looks_new: "question", variety: "layers" };

/**
 * Create the queue.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {Function} options.onSelect - called with `(index, image)` when an image becomes the current one.
 * @param {Function} options.onChange - called with `{total, loaded, loading, failed, orderReady}` when the list
 *   changes (`orderReady`: the `order.ready` of the list in the most useful order, else null).
 * @param {Object<string, string>} [options.scope] - extra query parameters for the images list (default none).
 * @returns {Object} the queue: `element`, `reload`, `select`, `move`, `current`, `index`, `itemAt`, `indexOfId`,
 *   `setLabel`, `update`, `remove`, `restore`, `setBoxes`, `setClasses`, `setScope`, `reveal`, `refresh`, `state`,
 *   `filter` and `loadMore`.
 */
export function createLabelQueue({ projectId, signal, classes: initial, onSelect, onChange, scope: initialScope = {} }) {
  let scope = initialScope;
  let classes = new Map(initial.map((item) => [item.id, item]));
  /** @type {Object[]} */
  let items = [];
  let total = 0;
  let filter = ALL;
  let current = -1;
  let loading = false;
  let failed = false;
  /** The `order.ready` of the last page in the most useful order, or null in another order. */
  let orderReady = null;
  let generation = 0;
  /** True while a reload that keeps the place swaps the rows (the old rows stay until the new page is in). */
  let swapping = false;

  const list = el("ul", { class: "queue-list", role: "listbox" });
  const sentinel = el("li", { class: "queue-sentinel", "aria-hidden": "true" });
  const status = el("p", { class: "muted queue-status", role: "status" });
  const retry = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => loadMore() });
  const element = el("div", { class: "queue" }, list, el("div", { class: "queue-foot" }, status, retry));

  const notify = () => onChange({ total, loaded: items.length, loading, failed, orderReady });

  /**
   * Say what the box of an image is, for a screen reader.
   * @param {Object} image - the image.
   * @param {number} index - its position.
   * @returns {string} for example "Image 3 of 40: tile.jpg, labelled Crack".
   */
  function describe(image, index) {
    const item = image.label ? classes.get(image.label.class_id) : null;
    const guess = item ? null : image.suggestion;
    let state = t("ui.label.queue.unlabeled");
    if (item) {
      state = personText(item, image.label.source);
    } else if (stateOf(image) !== "to_label") {
      state = stateText(image);
    } else if (guess?.level) {
      const blind = Boolean(image.reference && !image.reference.seen);
      const rejected = blind ? [] : (guess.rejected ?? []).map((id) => classes.get(id)).filter(Boolean);
      state = `${state}, ${suggestionText(blind ? null : (classes.get(guess.class_id) ?? null), guess.level, rejected)}`;
    }
    const reason = image.reason ? `, ${t(`ui.review.reason.${image.reason}`)}` : "";
    return `${t("ui.label.queue.item", { index: index + 1, total, name: image.name, state })}${reason}`;
  }

  /**
   * Draw the mark of a box: the class colour and name, or nothing while unlabelled.
   * @param {HTMLElement} box - the list item.
   * @param {Object} image - the image.
   * @param {number} index - its position.
   */
  function paintBox(box, image, index) {
    const item = image.label ? classes.get(image.label.class_id) : null;
    const guess = item || !image.suggestion?.level ? null : image.suggestion;
    const blind = Boolean(image.reference && !image.reference.seen);  // kept to measure: never the class of the guess
    const guessed = guess && guess.level !== "dont_know" && !blind ? (classes.get(guess.class_id) ?? null) : null;
    const marked = stateOf(image);
    const boxes = !item && marked !== "to_label" ? image.boxes ?? 0 : null;
    box.classList.toggle("is-labeled", (item !== undefined && item !== null) || boxes !== null);
    box.classList.toggle("is-suggested", guess !== null);
    box.classList.toggle("is-stale", !matchesStatus(filter, image.boxes ?? 0, Boolean(image.complete), image.absent ?? 0));  // no longer in this list: faded, not moved
    box.style.setProperty("--c", item ? item.color : guessed ? guessed.color : "transparent");
    box.setAttribute("aria-label", describe(image, index));
    const mark = box.querySelector(".queue-mark");
    mark.replaceChildren();
    if (item) {
      mark.append(personChip(item, { source: image.label.source, extra: "is-mini" }));
    } else if (boxes !== null) {
      mark.append(
        stateIcon(marked),
        el("span", { class: "queue-boxes", "aria-hidden": "true" }, icon("box"), el("span", { text: String(boxes) })),
      );
    } else if (guess) {
      mark.append(suggestionChip(guessed, guess.level, "is-mini", (guess.rejected ?? []).map((id) => classes.get(id)).filter(Boolean)));
    }
  }

  /**
   * Build the box of an image.
   * @param {Object} image - the image.
   * @param {number} index - its position.
   * @returns {HTMLElement} the list item.
   */
  function buildBox(image, index) {
    const box = el(
      "li",
      { class: "queue-item", role: "option", "aria-selected": "false", tabindex: "-1", "data-id": image.id, "data-index": String(index), title: image.name },
      el("img", { class: "queue-img", src: `/api/images/${image.id}/thumb`, alt: "", loading: "lazy", decoding: "async", draggable: "false" }),
      el("span", { class: "queue-number", "aria-hidden": "true", text: String(index + 1) }),
      el("span", { class: "queue-mark" }),
      image.reason
        ? el("span", { class: `queue-reason is-${image.reason}`, title: t(`ui.review.reason.${image.reason}`), "aria-hidden": "true" }, icon(REASON_ICONS[image.reason] ?? "info"))
        : null,
    );
    paintBox(box, image, index);
    return box;
  }

  /**
   * Write the texts of the foot (loading, error, retry button).
   */
  function paintFoot() {
    list.setAttribute("aria-label", t("ui.label.queue.title"));
    retry.textContent = t("ui.retry");
    retry.hidden = !failed;
    status.textContent = failed ? t("ui.label.queue.failed") : loading ? t("ui.loading") : "";
  }

  /**
   * Ask for the next page and add it.
   * @returns {Promise<boolean>} true when something was added.
   */
  async function loadMore() {
    if (loading || signal.aborted || (items.length > 0 && items.length >= total)) {
      return false;
    }
    loading = true;
    failed = false;
    paintFoot();
    notify();
    const mine = generation;
    try {
      const extra = new URLSearchParams(scope).toString();
      const path = `/api/projects/${projectId}/images?offset=${items.length}&limit=${PAGE_SIZE}&${filterQuery(filter)}${extra ? `&${extra}` : ""}`;
      const data = await api(path, { quiet: true });
      if (mine !== generation || signal.aborted) {
        return false;
      }
      total = data.items.length === 0 ? items.length : data.total;
      orderReady = data.order ? data.order.ready : null;
      sentinel.remove();
      const fragment = document.createDocumentFragment();
      const known = new Set(items.map((image) => image.id));
      for (const image of data.items.filter((item) => !known.has(item.id))) {
        fragment.append(buildBox(image, items.length));
        items.push(image);
      }
      list.append(fragment, sentinel);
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

  const observer = new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) {
      loadMore();
    }
  }, { root: list, rootMargin: "400px" });
  observer.observe(sentinel);
  signal.addEventListener("abort", () => observer.disconnect(), { once: true });

  /**
   * Scroll the list (and only the list, never the page around it) so a box is fully visible.
   * @param {HTMLElement} box - the list item.
   */
  function bring(box) {
    const view = list.getBoundingClientRect();
    const rect = box.getBoundingClientRect();
    list.scrollTop += rect.top < view.top ? rect.top - view.top : Math.max(0, rect.bottom - view.bottom);
    list.scrollLeft += rect.left < view.left ? rect.left - view.left : Math.max(0, rect.right - view.right);
  }

  /**
   * Make an image the current one: highlight it, scroll it into view and tell the page.
   * @param {number} index - its position (must be loaded).
   */
  function select(index) {
    const image = items[index];
    if (!image) {
      return;
    }
    list.children[current]?.setAttribute("aria-selected", "false");
    list.children[current]?.setAttribute("tabindex", "-1");
    current = index;
    const box = list.children[index];
    box.setAttribute("aria-selected", "true");
    box.setAttribute("tabindex", "0");
    bring(box);
    onSelect(index, image);
    if (index >= items.length - NEAR_END) {
      loadMore();
    }
  }

  /**
   * Go to the previous or the next image, loading the next page when the end of what is loaded is reached.
   * @param {number} step - -1 or 1.
   * @returns {Promise<boolean>} true when it moved.
   */
  async function move(step) {
    const target = current + step;
    if (target < 0) {
      return false;
    }
    if (target >= items.length && !(await loadMore())) {
      return false;
    }
    if (target >= items.length) {
      return false;
    }
    select(target);
    return true;
  }

  /**
   * Write the positions again from a box on (after a box was taken out or put back); the boxes before it only
   * get their spoken label again, because the total they quote changed.
   * @param {number} from - the first position that moved.
   */
  function renumber(from) {
    for (let index = 0; index < Math.min(from, items.length); index += 1) {
      list.children[index].setAttribute("aria-label", describe(items[index], index));
    }
    for (let index = from; index < items.length; index += 1) {
      const box = list.children[index];
      box.dataset.index = String(index);
      box.querySelector(".queue-number").textContent = String(index + 1);
      paintBox(box, items[index], index);
    }
  }

  /**
   * Measure where the current row is in the visible part of the list.
   * @returns {{top: number, left: number}|null} its offset from the top left of the list, or null without one.
   */
  function rowOffset() {
    const box = list.children[current];
    if (!box || box === sentinel) {
      return null;
    }
    const view = list.getBoundingClientRect();
    const rect = box.getBoundingClientRect();
    return { top: rect.top - view.top, left: rect.left - view.left };
  }

  /**
   * Scroll the list so the current row is where it was before a reload.
   * @param {{top: number, left: number}|null} offset - what `rowOffset` measured.
   */
  function putBack(offset) {
    const box = list.children[current];
    if (!box || offset === null) {
      return;
    }
    const view = list.getBoundingClientRect();
    const rect = box.getBoundingClientRect();
    list.scrollTop += rect.top - view.top - offset.top;
    list.scrollLeft += rect.left - view.left - offset.left;
  }

  /**
   * Find an image again after a reload: by its id, loading pages (up to `FIND_PAGES` beyond its old position).
   * @param {{id: string, index: number}} keep - the image and its old position.
   * @returns {Promise<number>} its new position, else the nearest next one by the old position (-1 when empty).
   */
  async function findAgain(keep) {
    let at = items.findIndex((image) => image.id === keep.id);
    const limit = keep.index + FIND_PAGES * PAGE_SIZE;
    while (at === -1 && items.length <= limit && items.length < total && (await loadMore())) {
      at = items.findIndex((image) => image.id === keep.id);
    }
    return at !== -1 ? at : Math.min(keep.index, items.length - 1);
  }

  list.addEventListener("click", (event) => {
    const box = event.target.closest(".queue-item");
    if (box && !swapping) {
      select(Number(box.dataset.index));
    }
  });
  list.addEventListener("keydown", (event) => {
    const box = event.target.closest(".queue-item");
    if (box && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      select(Number(box.dataset.index));
    }
  });

  return {
    element,
    /**
     * Start again for a filter and show its first image; with `keep`, show the same image again at the same place.
     * @param {{kind: string, classIds: string[]}} next - the filter.
     * @param {{id: string, index: number}|null} [keep] - the image to select again (else the nearest next by its old
     *   position); the old rows stay until the new page is in, and the selected row keeps its scroll offset.
     * @returns {Promise<boolean>} resolves when the first page is shown: false when it could not be read (with `keep`
     *   the old rows and the selection stay as they were).
     */
    async reload(next, keep = null) {
      const offset = keep ? rowOffset() : null;
      const old = keep ? [...list.children].filter((child) => child !== sentinel) : [];
      const before = { items, total, current, filter };
      generation += 1;
      filter = next;
      items = [];
      total = 0;
      current = -1;
      loading = false;
      failed = false;
      swapping = old.length > 0;
      list.setAttribute("aria-busy", "true");
      if (!swapping) {
        list.replaceChildren(sentinel);
      }
      await loadMore();
      list.removeAttribute("aria-busy");
      if (swapping && failed) {  // the list stays as it was; the page says it could not load
        ({ items, total, current, filter } = before);
        swapping = false;
        failed = false;
        paintFoot();
        notify();
        return false;
      }
      if (swapping) {
        for (const child of old) {
          child.remove();
        }
        swapping = false;
      }
      const at = keep ? await findAgain(keep) : 0;
      if (items.length > 0) {
        select(Math.max(0, at));
        putBack(offset);
      } else {
        onSelect(-1, null);
      }
      return !failed;
    },
    /**
     * Narrow the queue to a part of the project and start again.
     * @param {Object<string, string>} next - extra query parameters of the images list.
     * @returns {Promise<void>} resolves when the first page is shown (or failed).
     */
    setScope(next) {
      scope = next;
      return this.reload(filter);
    },
    /**
     * Scroll the current image into view (the strip was hidden while the image changed).
     */
    reveal() {
      if (list.children[current]) {
        bring(list.children[current]);
      }
    },
    select,
    move,
    loadMore,
    /**
     * Move the focus to the row of the current image, when the list is shown.
     * @returns {boolean} true when the row took the focus.
     */
    focus() {
      const box = list.children[current];
      if (!box || box === sentinel || !box.offsetParent) {
        return false;
      }
      box.focus({ preventScroll: true });
      return document.activeElement === box;
    },
    current: () => items[current] ?? null,
    index: () => current,
    itemAt: (index) => items[index] ?? null,
    indexOfId: (id) => items.findIndex((image) => image.id === id),
    /**
     * Change the label shown for an image of the strip.
     * @param {string} imageId - the image id.
     * @param {{class_id: string, source: string, rev: number}|null} label - the new label, or null for none.
     */
    setLabel(imageId, label) {
      const index = items.findIndex((image) => image.id === imageId);
      if (index !== -1) {
        items[index].label = label;
        paintBox(list.children[index], items[index], index);
      }
    },
    /**
     * Change what is known about an image of the strip (for example its suggestion after a reject) and draw it again.
     * @param {string} imageId - the image id.
     * @param {Object} patch - the fields to change.
     */
    update(imageId, patch) {
      const index = items.findIndex((image) => image.id === imageId);
      if (index !== -1) {
        Object.assign(items[index], patch);
        paintBox(list.children[index], items[index], index);
      }
    },
    /**
     * Take an image out of the strip at once (it was validated and left the list); the page then opens the next one.
     * @param {string} imageId - the image id.
     * @returns {{image: Object, index: number, wasCurrent: boolean}|null} what was taken out, or null when it is not here.
     */
    remove(imageId) {
      const index = items.findIndex((image) => image.id === imageId);
      if (index === -1) {
        return null;
      }
      const wasCurrent = index === current;
      const [image] = items.splice(index, 1);
      list.children[index].remove();
      total = Math.max(items.length, total - 1);
      if (wasCurrent) {
        current = -1;
      } else if (current > index) {
        current -= 1;
      }
      renumber(index);
      notify();
      if (items.length - index < NEAR_END) {
        loadMore();
      }
      return { image, index, wasCurrent };
    },
    /**
     * Put an image back at its place (an undo, or a write that failed).
     * @param {Object} image - the image as it was in the list.
     * @param {number} index - the place it had.
     * @returns {number} the place it has now.
     */
    restore(image, index) {
      if (items.some((item) => item.id === image.id)) {
        return items.findIndex((item) => item.id === image.id);
      }
      const at = Math.max(0, Math.min(index, items.length));
      items.splice(at, 0, image);
      total += 1;
      list.insertBefore(buildBox(image, at), list.children[at] ?? sentinel);
      if (current >= at) {
        current += 1;
      }
      renumber(at + 1);
      notify();
      return at;
    },
    /**
     * Change the box count shown for an image of the strip (annotation types of boxes).
     * @param {string} imageId - the image id.
     * @param {{boxes: number, complete: boolean}} marks - how many boxes it has and whether it is complete.
     */
    setBoxes(imageId, marks) {
      const index = items.findIndex((image) => image.id === imageId);
      if (index !== -1 && (items[index].boxes !== marks.boxes || items[index].complete !== marks.complete)) {
        items[index].boxes = marks.boxes;
        items[index].complete = marks.complete;
        paintBox(list.children[index], items[index], index);
      }
    },
    /**
     * Give the queue other classes (colours and names of the marks).
     * @param {Array<{id: string, name: string, color: string}>} next - the classes.
     */
    setClasses(next) {
      classes = new Map(next.map((item) => [item.id, item]));
      items.forEach((image, index) => paintBox(list.children[index], image, index));
    },
    /**
     * Write the texts again (after a language change).
     */
    refresh() {
      paintFoot();
      items.forEach((image, index) => paintBox(list.children[index], image, index));
    },
    state: () => ({ total, loaded: items.length, loading, failed, orderReady }),
    filter: () => filter,
  };
}
