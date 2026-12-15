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
const REASON_ICONS = { unsure: "warning", looks_new: "question", variety: "layers" };

/**
 * Create the queue.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {Function} options.onSelect - called with `(index, image)` when an image becomes the current one.
 * @param {Function} options.onChange - called with `{total, loaded, loading, failed, orderReady}` when the list
 *   changes (`orderReady`: the `order.ready` of the list in the most useful order, else null).
 * @param {Object<string, string|string[]>} [options.scope] - extra query parameters for the images list (default none).
 * @param {Function} [options.canLeave] - asked before the person moves to another image; false keeps the image on screen.
 * @returns {Object} the queue: `element`, `reload`, `select`, `move`, `goTo`, `current`, `index`, `itemAt`, `indexOfId`,
 *   `setLabel`, `update`, `remove`, `restore`, `setBoxes`, `setClasses`, `setScope`, `reveal`, `focus`, `refresh`,
 *   `state`, `filter` and `loadMore`.
 */
export function createLabelQueue({ projectId, signal, classes, onSelect, onChange, scope = {}, canLeave = () => true }) {
  const s = createState(projectId, signal, classes, onSelect, onChange, scope);
  s.canLeave = canLeave;
  const observer = new IntersectionObserver((entries) => entries.some((entry) => entry.isIntersecting) && loadMore(s), { root: s.list, rootMargin: "400px" });
  observer.observe(s.sentinel);
  signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  s.list.addEventListener("click", (event) => onListClick(s, event));
  s.list.addEventListener("keydown", (event) => onListKey(s, event));
  return {
    element: s.element,
    reload: (next, keep = null) => reload(s, next, keep),
    setScope: (next, quiet = false) => setScope(s, next, quiet),
    reveal: () => reveal(s),
    select: (index) => select(s, index),
    move: (step) => move(s, step),
    goTo: (index) => goTo(s, index),
    loadMore: () => loadMore(s),
    focus: () => focusCurrent(s),
    current: () => s.items[s.current] ?? null,
    index: () => s.current,
    itemAt: (index) => s.items[index] ?? null,
    indexOfId: (id) => indexOfId(s, id),
    setLabel: (imageId, label) => patchImage(s, imageId, { label }),
    update: (imageId, patch) => patchImage(s, imageId, patch),
    remove: (imageId) => remove(s, imageId),
    restore: (image, index) => restore(s, image, index),
    setBoxes: (imageId, marks) => setBoxes(s, imageId, marks),
    setClasses: (next) => setClasses(s, next),
    refresh: () => refresh(s),
    state: () => listState(s),
    filter: () => s.filter,
  };
}

/**
 * Make the state of the queue and its elements.
 * @param {string} projectId - the project.
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @param {Array<{id: string, name: string, color: string}>} classes - the classes of the project.
 * @param {Function} onSelect - called when an image becomes the current one.
 * @param {Function} onChange - called when the list changes.
 * @param {Object<string, string>} scope - extra query parameters for the images list.
 * @returns {Object} the state: `orderReady` is the `order.ready` of the last page in the most useful order (else
 *   null) and `swapping` is true while a reload that keeps the place swaps the rows (the old rows stay until the
 *   new page is in).
 */
function createState(projectId, signal, classes, onSelect, onChange, scope) {
  const s = { projectId, signal, onSelect, onChange, scope, classes: new Map(classes.map((item) => [item.id, item])) };
  Object.assign(s, { items: [], total: 0, filter: ALL, current: -1, loading: false, reading: null, failed: false, orderReady: null, generation: 0, swapping: false });
  s.list = el("ul", { class: "queue-list", role: "listbox" });
  s.sentinel = el("li", { class: "queue-sentinel", "aria-hidden": "true" });
  s.status = el("p", { class: "muted queue-status", role: "status" });
  s.retry = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => loadMore(s) });
  s.element = el("div", { class: "queue" }, s.list, el("div", { class: "queue-foot" }, s.status, s.retry));
  return s;
}

/**
 * Give what the page shows about the list.
 * @param {Object} s - the state of the queue.
 * @returns {{total: number, loaded: number, loading: boolean, failed: boolean, orderReady: boolean|null}} the numbers.
 */
function listState(s) {
  return { total: s.total, loaded: s.items.length, loading: s.loading, failed: s.failed, orderReady: s.orderReady };
}

/**
 * Tell the page that the list changed.
 * @param {Object} s - the state of the queue.
 */
function notify(s) {
  s.onChange(listState(s));
}

/**
 * Find an image among the loaded ones.
 * @param {Object} s - the state of the queue.
 * @param {string} id - the image id.
 * @returns {number} its position, or -1.
 */
function indexOfId(s, id) {
  return s.items.findIndex((image) => image.id === id);
}

/**
 * Say what the box of an image is, for a screen reader.
 * @param {Object} s - the state of the queue.
 * @param {Object} image - the image.
 * @param {number} index - its position.
 * @returns {string} for example "Image 3 of 40: tile.jpg, labelled Crack".
 */
function describe(s, image, index) {
  const item = image.label ? s.classes.get(image.label.class_id) : null;
  const guess = item ? null : image.suggestion;
  let state = t("ui.label.queue.unlabeled");
  if (item) {
    state = personText(item, image.label.source);
  } else if (stateOf(image) !== "to_label") {
    state = stateText(image);
  } else if (guess?.level) {
    const blind = Boolean(image.reference && !image.reference.seen);
    const rejected = blind ? [] : (guess.rejected ?? []).map((id) => s.classes.get(id)).filter(Boolean);
    state = `${state}, ${suggestionText(blind ? null : (s.classes.get(guess.class_id) ?? null), guess.level, rejected)}`;
  }
  const reason = image.reason ? `, ${t(`ui.review.reason.${image.reason}`)}` : "";
  return `${t("ui.label.queue.item", { index: index + 1, total: s.total, name: image.name, state })}${reason}`;
}

/**
 * Draw the mark of a box: the class colour and name, or nothing while unlabelled.
 * @param {Object} s - the state of the queue.
 * @param {HTMLElement} box - the list item.
 * @param {Object} image - the image.
 * @param {number} index - its position.
 */
function paintBox(s, box, image, index) {
  const item = image.label ? s.classes.get(image.label.class_id) : null;
  const guess = item || !image.suggestion?.level ? null : image.suggestion;
  const blind = Boolean(image.reference && !image.reference.seen);  // kept to measure: never the class of the guess
  const guessed = guess && guess.level !== "dont_know" && !blind ? (s.classes.get(guess.class_id) ?? null) : null;
  const marked = stateOf(image);
  const boxes = !item && marked !== "to_label" ? image.boxes ?? 0 : null;
  box.classList.toggle("is-labeled", (item !== undefined && item !== null) || boxes !== null);
  box.classList.toggle("is-suggested", guess !== null);
  box.classList.toggle("is-stale", !matchesStatus(s.filter, image.boxes ?? 0, Boolean(image.complete), image.absent ?? 0));  // no longer in this list: faded, not moved
  box.style.setProperty("--c", item ? item.color : guessed ? guessed.color : "transparent");
  box.setAttribute("aria-label", describe(s, image, index));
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
    mark.append(suggestionChip(guessed, guess.level, "is-mini", (guess.rejected ?? []).map((id) => s.classes.get(id)).filter(Boolean)));
  }
}

/**
 * Draw every loaded box again.
 * @param {Object} s - the state of the queue.
 */
function paintAll(s) {
  s.items.forEach((image, index) => paintBox(s, s.list.children[index], image, index));
}

/**
 * Build the box of an image.
 * @param {Object} s - the state of the queue.
 * @param {Object} image - the image.
 * @param {number} index - its position.
 * @returns {HTMLElement} the list item.
 */
function buildBox(s, image, index) {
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
  paintBox(s, box, image, index);
  return box;
}

/**
 * Write the texts of the foot (loading, error, retry button).
 * @param {Object} s - the state of the queue.
 */
function paintFoot(s) {
  s.list.setAttribute("aria-label", t("ui.label.queue.title"));
  s.retry.textContent = t("ui.retry");
  s.retry.hidden = !s.failed;
  s.status.textContent = s.failed ? t("ui.label.queue.failed") : s.loading ? t("ui.loading") : "";
}

/**
 * Write the texts again (after a language change).
 * @param {Object} s - the state of the queue.
 */
function refresh(s) {
  paintFoot(s);
  paintAll(s);
}

/**
 * Add a page that was read to the list (an image that a page repeats is dropped).
 * @param {Object} s - the state of the queue.
 * @param {{items: Object[], total: number, order?: Object}} data - the page.
 */
function addPage(s, data) {
  s.total = data.items.length === 0 ? s.items.length : data.total;
  s.orderReady = data.order ? data.order.ready : null;
  s.sentinel.remove();
  const fragment = document.createDocumentFragment();
  const known = new Set(s.items.map((image) => image.id));
  for (const image of data.items.filter((item) => !known.has(item.id))) {
    fragment.append(buildBox(s, image, s.items.length));
    s.items.push(image);
  }
  s.list.append(fragment, s.sentinel);
}

/**
 * Ask for the next page and add it; while a page is being read, wait for that one instead of asking twice.
 * @param {Object} s - the state of the queue.
 * @returns {Promise<boolean>} true when something was added.
 */
function loadMore(s) {
  if (s.loading && s.reading) {
    return s.reading;
  }
  if (s.loading || s.signal.aborted || (s.items.length > 0 && s.items.length >= s.total)) {
    return Promise.resolve(false);
  }
  s.reading = readPage(s);
  return s.reading;
}

/**
 * Read the next page of the list and add it.
 * @param {Object} s - the state of the queue.
 * @returns {Promise<boolean>} true when something was added.
 */
async function readPage(s) {
  s.loading = true;
  s.failed = false;
  paintFoot(s);
  notify(s);
  const mine = s.generation;
  try {
    // a list (the tags) becomes one parameter per value
    const extra = new URLSearchParams(Object.entries(s.scope).flatMap(([key, value]) => [value].flat().map((one) => [key, one]))).toString();
    const path = `/api/projects/${s.projectId}/images?offset=${s.items.length}&limit=${PAGE_SIZE}&${filterQuery(s.filter)}${extra ? `&${extra}` : ""}`;
    const data = await api(path, { quiet: true });
    if (mine !== s.generation || s.signal.aborted) {
      return false;
    }
    addPage(s, data);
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
 * Scroll the list (and only the list, never the page around it) so a box is fully visible.
 * @param {Object} s - the state of the queue.
 * @param {HTMLElement} box - the list item.
 */
function bring(s, box) {
  const view = s.list.getBoundingClientRect();
  const rect = box.getBoundingClientRect();
  s.list.scrollTop += rect.top < view.top ? rect.top - view.top : Math.max(0, rect.bottom - view.bottom);
  s.list.scrollLeft += rect.left < view.left ? rect.left - view.left : Math.max(0, rect.right - view.right);
}

/**
 * Scroll the current image into view (the strip was hidden while the image changed).
 * @param {Object} s - the state of the queue.
 */
function reveal(s) {
  if (s.list.children[s.current]) {
    bring(s, s.list.children[s.current]);
  }
}

/**
 * Make an image the current one: highlight it, scroll it into view and tell the page.
 * @param {Object} s - the state of the queue.
 * @param {number} index - its position (must be loaded).
 */
function select(s, index) {
  const image = s.items[index];
  if (!image) {
    return;
  }
  s.list.children[s.current]?.setAttribute("aria-selected", "false");
  s.list.children[s.current]?.setAttribute("tabindex", "-1");
  s.current = index;
  const box = s.list.children[index];
  box.setAttribute("aria-selected", "true");
  box.setAttribute("tabindex", "0");
  bring(s, box);
  s.onSelect(index, image);
  if (index >= s.items.length - NEAR_END) {
    loadMore(s);
  }
}

/**
 * Go to the previous or the next image, loading the next page when the end of what is loaded is reached.
 * @param {Object} s - the state of the queue.
 * @param {number} step - -1 or 1.
 * @returns {Promise<boolean>} true when it moved.
 */
async function move(s, step) {
  const target = s.current + step;
  if (target < 0 || !s.canLeave()) {
    return false;
  }
  if (target >= s.items.length && !(await loadMore(s))) {
    return false;
  }
  if (target >= s.items.length) {
    return false;
  }
  select(s, target);
  return true;
}

/**
 * Go to an image by its position (First, Last, a typed position), reading the pages up to it first.
 * @param {Object} s - the state of the queue.
 * @param {number} index - the position, kept inside the list.
 * @returns {Promise<boolean>} true when it moved.
 */
async function goTo(s, index) {
  const target = Math.max(0, Math.min(index, s.total - 1));
  if (target !== s.current && !s.canLeave()) {
    return false;
  }
  let more = true;
  while (target >= s.items.length && more) {
    more = await loadMore(s);
  }
  if (!s.items[target] || target === s.current) {
    return false;
  }
  select(s, target);
  return true;
}

/**
 * Move the focus to the row of the current image, when the list is shown.
 * @param {Object} s - the state of the queue.
 * @returns {boolean} true when the row took the focus.
 */
function focusCurrent(s) {
  const box = s.list.children[s.current];
  if (!box || box === s.sentinel || !box.offsetParent) {
    return false;
  }
  box.focus({ preventScroll: true });
  return document.activeElement === box;
}

/**
 * Select the image of a clicked row (not while the rows are being swapped).
 * @param {Object} s - the state of the queue.
 * @param {MouseEvent} event - the click.
 */
function onListClick(s, event) {
  const box = event.target.closest(".queue-item");
  if (box && !s.swapping && (Number(box.dataset.index) === s.current || s.canLeave())) {
    select(s, Number(box.dataset.index));
  }
}

/**
 * Select the image of the focused row with Enter or Space.
 * @param {Object} s - the state of the queue.
 * @param {KeyboardEvent} event - the key.
 */
function onListKey(s, event) {
  const box = event.target.closest(".queue-item");
  if (box && (event.key === "Enter" || event.key === " ")) {
    event.preventDefault();
    if (Number(box.dataset.index) === s.current || s.canLeave()) {
      select(s, Number(box.dataset.index));
    }
  }
}

/**
 * Write the positions again from a box on (after a box was taken out or put back); the boxes before it only get
 * their spoken label again, because the total they quote changed.
 * @param {Object} s - the state of the queue.
 * @param {number} from - the first position that moved.
 */
function renumber(s, from) {
  for (let index = 0; index < Math.min(from, s.items.length); index += 1) {
    s.list.children[index].setAttribute("aria-label", describe(s, s.items[index], index));
  }
  for (let index = from; index < s.items.length; index += 1) {
    const box = s.list.children[index];
    box.dataset.index = String(index);
    box.querySelector(".queue-number").textContent = String(index + 1);
    paintBox(s, box, s.items[index], index);
  }
}

/**
 * Measure where the current row is in the visible part of the list.
 * @param {Object} s - the state of the queue.
 * @returns {{top: number, left: number}|null} its offset from the top left of the list, or null without one.
 */
function rowOffset(s) {
  const box = s.list.children[s.current];
  if (!box || box === s.sentinel) {
    return null;
  }
  const view = s.list.getBoundingClientRect();
  const rect = box.getBoundingClientRect();
  return { top: rect.top - view.top, left: rect.left - view.left };
}

/**
 * Scroll the list so the current row is where it was before a reload.
 * @param {Object} s - the state of the queue.
 * @param {{top: number, left: number}|null} offset - what `rowOffset` measured.
 */
function putBack(s, offset) {
  const box = s.list.children[s.current];
  if (!box || offset === null) {
    return;
  }
  const view = s.list.getBoundingClientRect();
  const rect = box.getBoundingClientRect();
  s.list.scrollTop += rect.top - view.top - offset.top;
  s.list.scrollLeft += rect.left - view.left - offset.left;
}

/**
 * Find an image again after a reload: by its id, loading pages (up to `FIND_PAGES` beyond its old position).
 * @param {Object} s - the state of the queue.
 * @param {{id: string, index: number}} keep - the image and its old position.
 * @returns {Promise<number>} its new position, else the nearest next one by the old position (-1 when empty).
 */
async function findAgain(s, keep) {
  let at = indexOfId(s, keep.id);
  const limit = keep.index + FIND_PAGES * PAGE_SIZE;
  while (at === -1 && s.items.length <= limit && s.items.length < s.total && (await loadMore(s))) {
    at = indexOfId(s, keep.id);
  }
  return at !== -1 ? at : Math.min(keep.index, s.items.length - 1);
}

/**
 * Start again for a filter and show its first image; with `keep`, show the same image again at the same place.
 * @param {Object} s - the state of the queue.
 * @param {{kind: string, classIds: string[]}} next - the filter.
 * @param {{id: string, index: number}|null} keep - the image to select again (else the nearest next by its old
 *   position); the old rows stay until the new page is in, and the selected row keeps its scroll offset.
 * @returns {Promise<boolean>} resolves when the first page is shown: false when it could not be read (with `keep` the
 *   old rows and the selection stay as they were).
 */
async function reload(s, next, keep) {
  const offset = keep ? rowOffset(s) : null;
  const old = keep ? [...s.list.children].filter((child) => child !== s.sentinel) : [];
  const before = { items: s.items, total: s.total, current: s.current, filter: s.filter };
  s.generation += 1;
  Object.assign(s, { filter: next, items: [], total: 0, current: -1, loading: false, failed: false, swapping: old.length > 0 });
  s.list.setAttribute("aria-busy", "true");
  if (!s.swapping) {
    s.list.replaceChildren(s.sentinel);
  }
  await loadMore(s);
  s.list.removeAttribute("aria-busy");
  if (s.swapping && s.failed) {  // the list stays as it was; the page says it could not load
    Object.assign(s, before, { swapping: false, failed: false });
    paintFoot(s);
    notify(s);
    return false;
  }
  if (s.swapping) {
    for (const child of old) {
      child.remove();
    }
    s.swapping = false;
  }
  const at = keep ? await findAgain(s, keep) : 0;
  if (s.items.length > 0) {
    select(s, Math.max(0, at));
    putBack(s, offset);
  } else {
    s.onSelect(-1, null);
  }
  return !s.failed;
}

/**
 * Narrow the queue to a part of the project and start again.
 * @param {Object} s - the state of the queue.
 * @param {Object<string, string|string[]>} next - extra query parameters of the images list (a list gives one parameter per value).
 * @param {boolean} quiet - only keep the parameters for the next pages, without starting again (the same images
 *   match, as after a tag of the filter is renamed).
 * @returns {Promise<boolean>} resolves when the first page is shown (or failed); at once when `quiet`.
 */
function setScope(s, next, quiet) {
  s.scope = next;
  return quiet ? Promise.resolve(!s.failed) : reload(s, s.filter, null);
}

/**
 * Change what is known about an image of the strip (its label, or its suggestion after a reject) and draw it again.
 * @param {Object} s - the state of the queue.
 * @param {string} imageId - the image id.
 * @param {Object} patch - the fields to change.
 */
function patchImage(s, imageId, patch) {
  const index = indexOfId(s, imageId);
  if (index !== -1) {
    Object.assign(s.items[index], patch);
    paintBox(s, s.list.children[index], s.items[index], index);
  }
}

/**
 * Change the box count shown for an image of the strip (annotation types of boxes).
 * @param {Object} s - the state of the queue.
 * @param {string} imageId - the image id.
 * @param {{boxes: number, complete: boolean}} marks - how many boxes it has and whether it is complete.
 */
function setBoxes(s, imageId, marks) {
  const index = indexOfId(s, imageId);
  if (index !== -1 && (s.items[index].boxes !== marks.boxes || s.items[index].complete !== marks.complete)) {
    patchImage(s, imageId, { boxes: marks.boxes, complete: marks.complete });
  }
}

/**
 * Give the queue other classes (colours and names of the marks).
 * @param {Object} s - the state of the queue.
 * @param {Array<{id: string, name: string, color: string}>} next - the classes.
 */
function setClasses(s, next) {
  s.classes = new Map(next.map((item) => [item.id, item]));
  paintAll(s);
}

/**
 * Take an image out of the strip at once (it was validated and left the list); the page then opens the next one.
 * @param {Object} s - the state of the queue.
 * @param {string} imageId - the image id.
 * @returns {{image: Object, index: number, wasCurrent: boolean}|null} what was taken out, or null when it is not here.
 */
function remove(s, imageId) {
  const index = indexOfId(s, imageId);
  if (index === -1) {
    return null;
  }
  const wasCurrent = index === s.current;
  const [image] = s.items.splice(index, 1);
  s.list.children[index].remove();
  s.total = Math.max(s.items.length, s.total - 1);
  if (wasCurrent) {
    s.current = -1;
  } else if (s.current > index) {
    s.current -= 1;
  }
  renumber(s, index);
  notify(s);
  if (s.items.length - index < NEAR_END) {
    loadMore(s);
  }
  return { image, index, wasCurrent };
}

/**
 * Put an image back at its place (an undo, or a write that failed).
 * @param {Object} s - the state of the queue.
 * @param {Object} image - the image as it was in the list.
 * @param {number} index - the place it had.
 * @returns {number} the place it has now.
 */
function restore(s, image, index) {
  const here = indexOfId(s, image.id);
  if (here !== -1) {
    return here;
  }
  const at = Math.max(0, Math.min(index, s.items.length));
  s.items.splice(at, 0, image);
  s.total += 1;
  s.list.insertBefore(buildBox(s, image, at), s.list.children[at] ?? s.sentinel);
  if (s.current >= at) {
    s.current += 1;
  }
  renumber(s, at + 1);
  notify(s);
  return at;
}
