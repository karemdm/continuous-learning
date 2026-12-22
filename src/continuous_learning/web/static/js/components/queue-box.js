/**
 * The boxes of the queue of the Label screen: the thumbnail of each image with its number, its mark (the colour and
 * the name of its class, the count of its boxes or the suggestion) and the reason of the most useful order; drawn
 * again in place when what is known about an image changes, and kept where they were on screen across a reload.
 * @module components/queue-box
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { matchesStatus } from "../shell/image-filter.js";
import { isNoneOfThese, miniSetChips, setText } from "./class-set.js";
import { personText, suggestionChip, suggestionText } from "./provenance-chip.js";
import { stateIcon, stateOf, stateText } from "./status-mark.js";

/** The icon of each reason of the most useful order (the level icons, and layers for coverage). */
const REASON_ICONS = { unsure: "warning", looks_new: "question", variety: "layers" };

/**
 * Find an image among the loaded ones.
 * @param {Object} s - the state of the queue.
 * @param {string} id - the image id.
 * @returns {number} its position in the whole list, or -1.
 */
export function indexOfId(s, id) {
  const at = s.items.findIndex((image) => image.id === id);
  return at === -1 ? -1 : s.start + at;
}

/**
 * Give a loaded image by its position in the whole list (the strip holds the positions from `s.start` on).
 * @param {Object} s - the state of the queue.
 * @param {number} index - the position.
 * @returns {Object|null} the image, or null when it is not loaded.
 */
export function itemAt(s, index) {
  return index >= s.start ? (s.items[index - s.start] ?? null) : null;
}

/**
 * Give the box of a loaded image by its position in the whole list.
 * @param {Object} s - the state of the queue.
 * @param {number} index - the position.
 * @returns {HTMLElement|null} the list item, or null when it is not loaded.
 */
export function boxAt(s, index) {
  return itemAt(s, index) ? s.list.children[index - s.start] : null;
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
  if (setText(image, s.classes)) {
    state = setText(image, s.classes);
  } else if (item) {
    state = personText(item, image.label.source);
  } else if (stateOf(image) !== "to_label") {
    state = stateText(image, s.words);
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
  const none = isNoneOfThese(image);
  box.classList.toggle("is-labeled", Boolean(item) || none || boxes !== null);
  box.classList.toggle("is-suggested", guess !== null);
  box.classList.toggle("is-stale", !matchesStatus(s.filter, stateOf(image)));  // no longer in this list: faded, not moved
  box.style.setProperty("--c", item ? item.color : guessed ? guessed.color : "transparent");
  box.setAttribute("aria-label", describe(s, image, index));
  const mark = box.querySelector(".queue-mark");
  mark.replaceChildren();
  if (item || none) {
    mark.append(...miniSetChips(image, s.classes));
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
export function paintAll(s) {
  s.items.forEach((image, at) => paintBox(s, s.list.children[at], image, s.start + at));
}

/**
 * Build the box of an image.
 * @param {Object} s - the state of the queue.
 * @param {Object} image - the image.
 * @param {number} index - its position.
 * @returns {HTMLElement} the list item.
 */
export function buildBox(s, image, index) {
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
 * Write the positions again from a box on (after a box was taken out or put back); the boxes before it only get
 * their spoken label again, because the total they quote changed.
 * @param {Object} s - the state of the queue.
 * @param {number} from - the first position that moved.
 */
export function renumber(s, from) {
  const end = s.start + s.items.length;
  for (let index = s.start; index < Math.min(from, end); index += 1) {
    boxAt(s, index).setAttribute("aria-label", describe(s, itemAt(s, index), index));
  }
  for (let index = Math.max(from, s.start); index < end; index += 1) {
    const box = boxAt(s, index);
    box.dataset.index = String(index);
    box.querySelector(".queue-number").textContent = String(index + 1);
    paintBox(s, box, itemAt(s, index), index);
  }
}

/**
 * Measure where the current row is in the visible part of the list.
 * @param {Object} s - the state of the queue.
 * @returns {{top: number, left: number}|null} its offset from the top left of the list, or null without one.
 */
export function rowOffset(s) {
  const box = boxAt(s, s.current);
  if (!box) {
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
export function putBack(s, offset) {
  const box = boxAt(s, s.current);
  if (!box || offset === null) {
    return;
  }
  const view = s.list.getBoundingClientRect();
  const rect = box.getBoundingClientRect();
  s.list.scrollTop += rect.top - view.top - offset.top;
  s.list.scrollLeft += rect.left - view.left - offset.left;
}

/**
 * Change what is known about an image of the strip (its label, or its suggestion after a reject) and draw it again.
 * @param {Object} s - the state of the queue.
 * @param {string} imageId - the image id.
 * @param {Object} patch - the fields to change.
 */
export function patchImage(s, imageId, patch) {
  const index = indexOfId(s, imageId);
  if (index !== -1) {
    Object.assign(itemAt(s, index), patch);
    paintBox(s, boxAt(s, index), itemAt(s, index), index);
  }
}

/**
 * Change the box count shown for an image of the strip (annotation types of boxes).
 * @param {Object} s - the state of the queue.
 * @param {string} imageId - the image id.
 * @param {{boxes: number, complete: boolean, status: ?string}} marks - how many boxes it has, whether it is complete
 *   and its state as the server last saved it (none keeps the state the queue has).
 */
export function setBoxes(s, imageId, marks) {
  const index = indexOfId(s, imageId);
  const image = itemAt(s, index);
  const status = marks.status ?? image?.status;
  if (image && (image.boxes !== marks.boxes || image.complete !== marks.complete || image.status !== status)) {
    patchImage(s, imageId, { boxes: marks.boxes, complete: marks.complete, status });
  }
}

/**
 * Give the queue other classes (colours and names of the marks).
 * @param {Object} s - the state of the queue.
 * @param {Array<{id: string, name: string, color: string}>} next - the classes.
 */
export function setClasses(s, next) {
  s.classes = new Map(next.map((item) => [item.id, item]));
  paintAll(s);
}
