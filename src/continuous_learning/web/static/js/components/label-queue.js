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
 * @module components/label-queue
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { ALL, filterQuery, matchesMarks } from "../shell/image-filter.js";
import { personChip, personText, suggestionChip, suggestionText } from "./provenance-chip.js";

const PAGE_SIZE = 200;
const NEAR_END = 30;

/**
 * Create the queue.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {Function} options.onSelect - called with `(index, image)` when an image becomes the current one.
 * @param {Function} options.onChange - called with `{total, loaded, loading, failed}` when the list changes.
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
  let generation = 0;

  const list = el("ul", { class: "queue-list", role: "listbox" });
  const sentinel = el("li", { class: "queue-sentinel", "aria-hidden": "true" });
  const status = el("p", { class: "muted queue-status", role: "status" });
  const retry = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => loadMore() });
  const element = el("div", { class: "queue" }, list, el("div", { class: "queue-foot" }, status, retry));

  const notify = () => onChange({ total, loaded: items.length, loading, failed });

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
    } else if (image.boxes || image.complete) {
      state = [t("ui.boxes.count", { count: image.boxes ?? 0 }), image.complete ? t("ui.boxes.state.complete") : null].filter(Boolean).join(", ");
    } else if (guess?.level) {
      const blind = Boolean(image.reference && !image.reference.seen);
      state = `${state}, ${suggestionText(blind ? null : (classes.get(guess.class_id) ?? null), guess.level)}`;
    }
    return t("ui.label.queue.item", { index: index + 1, total, name: image.name, state });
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
    const boxes = !item && (image.boxes > 0 || image.complete) ? image.boxes ?? 0 : null;
    box.classList.toggle("is-labeled", (item !== undefined && item !== null) || boxes !== null);
    box.classList.toggle("is-suggested", guess !== null);
    box.classList.toggle("is-stale", !matchesMarks(filter, image.boxes ?? 0, Boolean(image.complete)));  // no longer in this list: faded, not moved
    box.style.setProperty("--c", item ? item.color : guessed ? guessed.color : "transparent");
    box.setAttribute("aria-label", describe(image, index));
    const mark = box.querySelector(".queue-mark");
    mark.replaceChildren();
    if (item) {
      mark.append(personChip(item, { source: image.label.source, extra: "is-mini" }));
    } else if (boxes !== null) {
      mark.append(
        ...(image.complete ? [el("span", { class: "queue-check", "aria-hidden": "true" }, icon("check"))] : []),
        el("span", { class: "queue-boxes", "aria-hidden": "true" }, icon("box"), el("span", { text: String(boxes) })),
      );
    } else if (guess) {
      mark.append(suggestionChip(guessed, guess.level, "is-mini"));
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
   * Write the positions again from a box on (after a box was taken out or put back).
   * @param {number} from - the first position that moved.
   */
  function renumber(from) {
    for (let index = from; index < items.length; index += 1) {
      const box = list.children[index];
      box.dataset.index = String(index);
      box.querySelector(".queue-number").textContent = String(index + 1);
      paintBox(box, items[index], index);
    }
  }

  list.addEventListener("click", (event) => {
    const box = event.target.closest(".queue-item");
    if (box) {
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
     * Start again for a filter and show its first image.
     * @param {{kind: string, classId: string|null}} next - the filter.
     * @returns {Promise<void>} resolves when the first page is shown (or failed).
     */
    async reload(next) {
      generation += 1;
      filter = next;
      items = [];
      total = 0;
      current = -1;
      loading = false;
      failed = false;
      list.replaceChildren(sentinel);
      await loadMore();
      if (items.length > 0) {
        select(0);
      } else {
        onSelect(-1, null);
      }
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
      list.insertBefore(buildBox(image, at), list.children[at] ?? sentinel);
      total += 1;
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
    state: () => ({ total, loaded: items.length, loading, failed }),
    filter: () => filter,
  };
}
