/**
 * The queue of the Label screen: a strip of thumbnails (a column on wide screens, a row on phones) with the
 * image being labelled highlighted and each labelled image marked with the colour and the name of its class (or,
 * for boxes, the number of boxes).
 *
 * The list is loaded in pages as the person gets near the end, for the filter chosen (unlabelled first by
 * default) and for the `scope`: extra query parameters of the images list that narrow it to a part of the
 * project (for example the images of one job), so the screen scopes the queue without changing this module. The
 * strip holds one stretch of the list: going to a far position (Last, a typed number) reads only the page around
 * it, and the pages before it come as the person scrolls or steps back, so a long list never fills the page. Labelling an image keeps it in the strip with its new mark, so positions never jump under the
 * person's eyes and an undo can go back to it; in the review of suggestions the screen takes a validated image out
 * at once (`remove`) and puts it back at its place on undo or on a failed write (`restore`). Pages are asked from
 * `offset = loaded`, so a list that shrinks on the server as it shrinks here never skips an image, and an image
 * that a page repeats is dropped.
 *
 * In the most useful order ("Most useful first") each image the order ranked carries its reason as an icon in a
 * corner, with the word in its title and in its accessible name: Unsure, Looks new or Adds variety (never a number).
 * @module components/label/label-queue
 */

import { api } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { ALL, CHECKING, filterQuery, ISSUES } from "../../shell/image-filter.js";
import { boxAt, buildBox, indexOfId, itemAt, paintAll, patchImage, putBack, renumber, rowOffset, setBoxes, setClasses } from "../queue-box.js";

const PAGE_SIZE = 200;
const NEAR_END = 30;
/** The images kept before a far position the strip jumps to, so the person sees where it is. */
const BEFORE_JUMP = 50;
/** How close to the start of the strip (px) a scroll reads the page before it. */
const NEAR_START_PX = 400;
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
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js` says shapes, not boxes,
 *   in a segmentation type).
 * @param {Function|null} [options.adapt] - called with each image read, before it is drawn (the Label screen of a
 *   project with several classes per image gives an image marked "none of these" its label there).
 * @param {Function} [options.settle] - resolves when the labels already sent are saved; a reload waits for it, so a
 *   list opened right after labelling (Labeled) has every image just labelled.
 * @returns {Object} the queue: `element`, `reload`, `select`, `move`, `goTo`, `openId`, `path`, `current`, `index`,
 *   `itemAt`, `indexOfId`, `setLabel`, `update`, `remove`, `restore`, `setBoxes`, `watch`, `setClasses`, `setScope`,
 *   `reveal`, `focus`, `refresh`, `state`, `filter` and `loadMore`. `path(offset, limit, around)` is the address of a
 *   page of the list with its filter and scope; `watch(listener)` calls the listener with the id of an image whose
 *   label or marks changed or that left the list.
 */
export function createLabelQueue({ projectId, signal, classes, onSelect, onChange, scope = {}, canLeave = () => true, words = t, adapt = null, settle = () => Promise.resolve() }) {
  const s = createState(projectId, signal, classes, onSelect, onChange, scope);
  s.canLeave = canLeave;
  s.adapt = adapt;
  s.settle = settle;
  s.words = words;
  const observer = new IntersectionObserver((entries) => entries.some((entry) => entry.isIntersecting) && loadMore(s), { root: s.list, rootMargin: "400px" });
  observer.observe(s.sentinel);
  signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  s.list.addEventListener("click", (event) => onListClick(s, event));
  s.list.addEventListener("keydown", (event) => onListKey(s, event));
  s.list.addEventListener("scroll", () => s.start > 0 && s.list.scrollTop + s.list.scrollLeft < NEAR_START_PX && loadBefore(s), { passive: true });
  return {
    element: s.element,
    reload: (next, keep = null) => reload(s, next, keep),
    setScope: (next, quiet = false) => setScope(s, next, quiet),
    reveal: () => reveal(s),
    select: (index) => select(s, index),
    move: (step) => move(s, step),
    goTo: (index) => goTo(s, index),
    openId: (id) => openId(s, id),
    path: (offset, limit, around = null) => pagePath(s, offset, limit, around),
    loadMore: () => loadMore(s),
    focus: () => focusCurrent(s),
    current: () => itemAt(s, s.current),
    index: () => s.current,
    itemAt: (index) => itemAt(s, index),
    indexOfId: (id) => indexOfId(s, id),
    setLabel: (imageId, label) => told(s, imageId, patchImage(s, imageId, { label })),
    update: (imageId, patch) => told(s, imageId, patchImage(s, imageId, patch)),
    remove: (imageId) => told(s, imageId, remove(s, imageId)),
    restore: (image, index) => restore(s, image, index),
    setBoxes: (imageId, marks) => told(s, imageId, setBoxes(s, imageId, marks)),
    watch: (listener) => s.watchers.push(listener),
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
 * @returns {Object} the state: `start` is the position of the first image held, `orderReady` is the `order.ready` of
 *   the last page in the most useful order (else null), `swapping` is true while a reload that keeps the place
 *   swaps the rows (the old rows stay until the new page is in) and `reloading` is true until a reload selects its
 *   image (the list is not empty yet).
 */
function createState(projectId, signal, classes, onSelect, onChange, scope) {
  const s = { projectId, signal, onSelect, onChange, scope, watchers: [], classes: new Map(classes.map((item) => [item.id, item])) };
  Object.assign(s, { items: [], start: 0, around: null, total: 0, filter: ALL, current: -1, loading: false, reading: null, failed: false, orderReady: null, generation: 0, swapping: false, reloading: false });
  s.list = el("ul", { class: "queue-list", role: "listbox" });
  s.sentinel = el("li", { class: "queue-sentinel", "aria-hidden": "true" });
  s.status = el("p", { class: "muted queue-status", role: "status" });
  s.retry = el("button", { type: "button", class: "btn btn-secondary", hidden: true, onclick: () => loadMore(s) });
  s.element = el("div", { class: "queue" }, s.list, el("div", { class: "queue-foot" }, s.status, s.retry));
  return s;
}

/**
 * Tell the listeners of `watch` that an image of the list changed (its label or marks) or left it.
 * @param {Object} s - the state of the queue.
 * @param {string} imageId - the image.
 * @param {*} result - what the change gave, handed back.
 * @returns {*} the result.
 */
function told(s, imageId, result) {
  for (const listener of s.watchers) {
    listener(imageId);
  }
  return result;
}

/**
 * Give what the page shows about the list.
 * @param {Object} s - the state of the queue.
 * @returns {{total: number, loaded: number, loading: boolean, failed: boolean, orderReady: boolean|null}} the numbers.
 */
function listState(s) {
  return { total: s.total, loaded: s.items.length, loading: s.loading || s.reloading, failed: s.failed, orderReady: s.orderReady };
}

/**
 * Tell the page that the list changed.
 * @param {Object} s - the state of the queue.
 */
function notify(s) {
  s.onChange(listState(s));
}

/** The heading of the list for each kind of filter; the others are the images to label. */
const QUEUE_TITLES = {
  all: "ui.label.queue.title_all",
  class: "ui.label.queue.title_labeled",  // classes alone list labeled images
  review: "ui.label.queue.title_review",
  labeled: "ui.label.queue.title_labeled",
  status: "ui.label.queue.title_status",
  [CHECKING]: "ui.label.queue.title_check",
  [ISSUES]: "ui.label.queue.title_issues",
};

/**
 * Give the heading of the list for the filter on screen.
 * @param {{kind?: string}|null} filter - the filter of the queue.
 * @returns {string} the text key of the heading.
 */
export function queueTitle(filter) {
  return QUEUE_TITLES[filter?.kind] ?? "ui.label.queue.title";
}

/** The name of the list the position counts, for each kind of filter; the others are the images to label. */
const POSITION_LISTS = {
  all: "ui.status.all",
  class: "ui.review.segment.labeled",
  review: "ui.review.segment_short.review",
  labeled: "ui.review.segment.labeled",
  status: "ui.review.segment.labeled",
  [CHECKING]: "ui.check.open",
  [ISSUES]: "ui.label.queue.title_issues",
};

/**
 * Say where the image is in the list on screen and name that list ("2 of 5 · To label").
 * @param {{kind?: string}|null} filter - the filter of the queue.
 * @param {number} index - the position of the image, from 0.
 * @param {number} total - the images of the list.
 * @returns {string} the text.
 */
export function positionText(filter, index, total) {
  const list = t(POSITION_LISTS[filter?.kind] ?? "ui.review.segment.to_label");
  return t("ui.label.position", { index: formatNumber(index + 1), total: formatNumber(total), list });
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
  s.total = data.items.length === 0 ? s.start + s.items.length : data.total;
  s.orderReady = data.order ? data.order.ready : null;
  s.sentinel.remove();
  const fragment = document.createDocumentFragment();
  const known = new Set(s.items.map((image) => image.id));
  for (const image of data.items.filter((item) => !known.has(item.id))) {
    fragment.append(buildBox(s, image, s.start + s.items.length));
    s.items.push(image);
  }
  s.list.append(fragment, s.sentinel);
}

/**
 * Add the page just before the strip at its start, keeping the rows on screen where they are.
 * @param {Object} s - the state of the queue.
 * @param {{items: Object[], total: number}} data - the page.
 */
function addEarlier(s, data) {
  s.total = data.total;
  const known = new Set(s.items.map((image) => image.id));
  const fresh = data.items.filter((item) => !known.has(item.id));
  const anchor = s.list.firstElementChild;
  const before = anchor.getBoundingClientRect();
  s.start = fresh.length === 0 ? 0 : Math.max(0, s.start - fresh.length);  // nothing new: stop asking
  const fragment = document.createDocumentFragment();
  fresh.forEach((image, at) => fragment.append(buildBox(s, image, s.start + at)));
  s.items.unshift(...fresh);
  s.list.prepend(fragment);
  if (fresh.length === 0) {
    renumber(s, 0);
  }
  const after = anchor.getBoundingClientRect();
  s.list.scrollTop += after.top - before.top;
  s.list.scrollLeft += after.left - before.left;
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
  if (s.loading || s.signal.aborted || (s.items.length > 0 && s.start + s.items.length >= s.total)) {
    return Promise.resolve(false);
  }
  s.reading = readPage(s, false);
  return s.reading;
}

/**
 * Ask for the page before the start of the strip and add it (after the page being read, if any).
 * @param {Object} s - the state of the queue.
 * @returns {Promise<boolean>} true when something was added.
 */
function loadBefore(s) {
  if (s.loading && s.reading) {
    return s.reading.then(() => loadBefore(s));
  }
  if (s.loading || s.signal.aborted || s.start === 0) {
    return Promise.resolve(false);
  }
  s.reading = readPage(s, true);
  return s.reading;
}

/**
 * Give the address of a page of the list.
 * @param {Object} s - the state of the queue.
 * @param {number} offset - the position of its first image (with `around`, the images shown before that one).
 * @param {number} limit - the most images it holds.
 * @param {string|null} around - the id of an image the page must hold, or null.
 * @returns {string} the path of the images list.
 */
function pagePath(s, offset, limit, around) {
  // a list (the tags) becomes one parameter per value
  const extra = new URLSearchParams(Object.entries(s.scope).flatMap(([key, value]) => [value].flat().map((one) => [key, one]))).toString();
  const near = around ? `&around=${encodeURIComponent(around)}` : "";
  return `/api/projects/${s.projectId}/images?offset=${offset}&limit=${limit}${near}&${filterQuery(s.filter)}${extra ? `&${extra}` : ""}`;
}

/**
 * Read the next page of the list, or the one before the strip, and add it. The first page after a reload that
 * keeps an image is the page around that image, wherever it is in the list.
 * @param {Object} s - the state of the queue.
 * @param {boolean} earlier - true for the page before the start of the strip.
 * @returns {Promise<boolean>} true when something was added.
 */
async function readPage(s, earlier) {
  s.loading = true;
  s.failed = false;
  paintFoot(s);
  notify(s);
  const mine = s.generation;
  const around = earlier ? null : s.around;
  const from = earlier ? Math.max(0, s.start - PAGE_SIZE) : around ? BEFORE_JUMP : s.start + s.items.length;
  try {
    const data = await api(pagePath(s, from, earlier ? s.start - from : PAGE_SIZE, around), { quiet: true });
    if (mine !== s.generation || s.signal.aborted) {
      return false;
    }
    data.items.forEach((image) => s.adapt?.(image));
    if (around) {
      Object.assign(s, { start: data.offset, around: null });
    }
    if (earlier) {
      addEarlier(s, data);
    } else {
      addPage(s, data);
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
  const box = boxAt(s, s.current);
  if (box) {
    bring(s, box);
  }
}

/**
 * Make an image the current one: highlight it, scroll it into view and tell the page.
 * @param {Object} s - the state of the queue.
 * @param {number} index - its position (must be loaded).
 */
function select(s, index) {
  const image = itemAt(s, index);
  if (!image) {
    return;
  }
  boxAt(s, s.current)?.setAttribute("aria-selected", "false");
  boxAt(s, s.current)?.setAttribute("tabindex", "-1");
  s.current = index;
  const box = boxAt(s, index);
  box.setAttribute("aria-selected", "true");
  box.setAttribute("tabindex", "0");
  bring(s, box);
  s.onSelect(index, image);
  if (index >= s.start + s.items.length - NEAR_END) {
    loadMore(s);
  } else if (index < s.start + NEAR_END) {
    loadBefore(s);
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
  if (target >= s.start + s.items.length && !(await loadMore(s))) {
    return false;
  }
  if (target < s.start && !(await loadBefore(s))) {
    return false;
  }
  if (!itemAt(s, target)) {
    return false;
  }
  select(s, target);
  return true;
}

/**
 * Hold a new stretch of the list from a far position: only the page around it is read.
 * @param {Object} s - the state of the queue.
 * @param {number} target - the position to show.
 * @returns {Promise<boolean>} true when the page was read.
 */
function jump(s, target) {
  s.generation += 1;
  Object.assign(s, { items: [], start: Math.max(0, target - BEFORE_JUMP), around: null, current: -1, loading: false, failed: false });
  s.list.replaceChildren(s.sentinel);
  return loadMore(s);
}

/**
 * Go to an image by its position (First, Last, a typed position): a near one reads the pages up to it, a far one
 * only the page around it.
 * @param {Object} s - the state of the queue.
 * @param {number} index - the position, kept inside the list.
 * @returns {Promise<boolean>} true when it moved.
 */
async function goTo(s, index) {
  const target = Math.max(0, Math.min(index, s.total - 1));
  if (target !== s.current && !s.canLeave()) {
    return false;
  }
  if (target < s.start - PAGE_SIZE || target >= s.start + s.items.length + PAGE_SIZE) {
    await jump(s, target);
  }
  let more = true;
  while (target >= s.start + s.items.length && more) {
    more = await loadMore(s);
  }
  while (target < s.start && more) {
    more = await loadBefore(s);
  }
  if (!itemAt(s, target) || target === s.current) {
    return false;
  }
  select(s, target);
  return true;
}

/**
 * Go to an image by its id: a loaded one like a typed position, a far one by reading the list around it.
 * @param {Object} s - the state of the queue.
 * @param {string} id - the image.
 * @returns {Promise<boolean>} true when it moved.
 */
async function openId(s, id) {
  const index = indexOfId(s, id);
  if (index !== -1) {
    return goTo(s, index);
  }
  if (!s.canLeave()) {
    return false;
  }
  return reload(s, s.filter, { id, index: s.current });
}

/**
 * Move the focus to the row of the current image, when the list is shown.
 * @param {Object} s - the state of the queue.
 * @returns {boolean} true when the row took the focus.
 */
function focusCurrent(s) {
  const box = boxAt(s, s.current);
  if (!box || !box.offsetParent) {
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
 * Find an image again after a reload (the first page is the one around it); when it left the list, read the page
 * of its old position.
 * @param {Object} s - the state of the queue.
 * @param {{id: string, index: number}} keep - the image and its old position.
 * @returns {Promise<number>} its new position, else the nearest next one by the old position.
 */
async function findAgain(s, keep) {
  const at = indexOfId(s, keep.id);
  if (at !== -1) {
    return at;
  }
  if (keep.index >= s.start + s.items.length && keep.index < s.total) {
    await jump(s, keep.index);
  }
  return Math.max(s.start, Math.min(keep.index, s.start + s.items.length - 1));
}

/**
 * Start again for a filter and show its first image; with `keep`, show the same image again at the same place.
 * @param {Object} s - the state of the queue.
 * @param {{kind: string, classIds: string[]}} next - the filter.
 * @param {{id: string, index: number}|null} keep - the image to select again (else the nearest next by its old
 *   position); the first page read is the one around it, the old rows stay until the new page is in, and the
 *   selected row keeps its scroll offset.
 * @returns {Promise<boolean>} resolves when the first page is shown: false when it could not be read (with `keep` the
 *   old rows and the selection stay as they were).
 */
async function reload(s, next, keep) {
  s.list.setAttribute("aria-busy", "true");
  await s.settle();  // the labels sent before are saved first: the list read has them
  const offset = keep ? rowOffset(s) : null;
  const old = keep ? [...s.list.children].filter((child) => child !== s.sentinel) : [];
  const before = { items: s.items, start: s.start, total: s.total, current: s.current, filter: s.filter };
  s.generation += 1;
  Object.assign(s, { filter: next, items: [], start: 0, around: keep?.id || null, total: 0, current: -1, loading: false, failed: false, swapping: old.length > 0, reloading: true });
  if (!s.swapping) {
    s.list.replaceChildren(s.sentinel);
  }
  await loadMore(s);
  s.list.removeAttribute("aria-busy");
  if (s.swapping && s.failed) {  // the list stays as it was; the page says it could not load
    Object.assign(s, before, { around: null, swapping: false, failed: false, reloading: false });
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
  s.reloading = false;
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
  boxAt(s, index).remove();
  const [image] = s.items.splice(index - s.start, 1);
  s.total = Math.max(s.start + s.items.length, s.total - 1);
  if (wasCurrent) {
    s.current = -1;
  } else if (s.current > index) {
    s.current -= 1;
  }
  renumber(s, index);
  notify(s);
  if (s.start + s.items.length - index < NEAR_END) {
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
  const at = Math.max(s.start, Math.min(index, s.start + s.items.length));
  s.items.splice(at - s.start, 0, image);
  s.total += 1;
  s.list.insertBefore(buildBox(s, image, at), s.list.children[at - s.start] ?? s.sentinel);
  if (s.current >= at) {
    s.current += 1;
  }
  renumber(s, at + 1);
  notify(s);
  return at;
}
