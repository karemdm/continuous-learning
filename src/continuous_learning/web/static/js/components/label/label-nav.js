/**
 * Moving through the images of the Label screen: showing one, going to the next, changing the scope and the queue.
 * @module components/label/label-nav
 */

import { quietly } from "../../shell/api.js";
import { sectionHref } from "../../shell/current-project.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { writeSetting } from "../../shell/store.js";
import { openNear } from "./label-check.js";
import { formatScope } from "./label-scope.js";
import { takeLabel } from "./label-answer.js";
import { setOf } from "./label-multi.js";
import { PRELOAD_AHEAD, QUEUE_KEY } from "./label-config.js";
import {
  hiddenHeld,
  paintCurrent,
  paintQueue,
  showEmptyState,
  showEnd,
  showListEmpty,
  showNote,
} from "./label-paint.js";
import { scheduleSummary } from "./label-review.js";
import { q } from "./label-state.js";

/**
 * Write the size of the image under its name, in the number format of the language in use.
 * @param {Object} s - the state of the editor.
 * @param {Object|null} image - the image on screen.
 */
export function paintDimensions(s, image) {
  q(s, "#label-dimensions").textContent = image ? t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }) : "";
}

/**
 * Open an image of the queue on screen.
 * @param {Object} s - the state of the editor.
 * @param {number} index - its position (-1 when the queue is empty).
 * @param {Object|null} image - the image.
 */
export function showImage(s, index, image) {
  showNote(s, null);
  showEmptyState(s, null);
  // nothing is saved before an image is on screen, and a write of the previous image says nothing here: only a change made on this image (or an error) shows
  q(s, "#label-save").hidden = !image || q(s, "#label-save").dataset.state !== "error";
  q(s, "#label-picker-host").inert = !image;  // no class can be given to an image that is not in the list
  paintQueue(s);
  q(s, "#label-name").textContent = image ? image.name : "";
  q(s, "#label-name").title = image ? image.name : "";  // the full name when a phone shortens it
  q(s, "#label-sep").hidden = !image;
  paintDimensions(s, image);
  s.frames?.show(image);
  s.range?.show(image);
  s.picker.setCurrent(s.multi ? (setOf(image) ?? []) : (image?.label?.class_id ?? null));
  s.openSuggestion = null;
  if (image && !image.label) {
    loadSuggestion(s, image);  // first: while it is read the strip says nothing rather than "no label yet"
  }
  paintCurrent(s);
  if (!image) {
    s.where?.setImage(null);
    s.region?.setImage(null);
    s.canvas.clear();
    q(s, "#label-canvas").classList.add("is-empty");
    showListEmpty(s);
    return;
  }
  q(s, "#label-canvas").classList.remove("is-empty");
  const item = image.label ? s.byId.get(image.label.class_id) : null;
  s.where?.setImage(image.id);
  s.region?.setImage(image);
  s.canvas.show({ thumb: `/api/images/${image.id}/thumb`, screen: `/api/images/${image.id}/screen`, src: `/api/images/${image.id}/view`, alt: item ? `${image.name}, ${item.name}` : image.name, width: image.width, height: image.height });
  for (let step = 1; step <= PRELOAD_AHEAD; step += 1) {
    const next = s.queue.itemAt(index + step);
    if (next) {
      s.canvas.preload(`/api/images/${next.id}/screen`);
      quietly(s.session.load(next.id));
    }
  }
  const wrote = s.session.changes();
  s.session.load(image.id).then(
    (info) => {
      if (s.signal.aborted || s.queue.current()?.id !== image.id || s.session.changes() !== wrote) {
        return;  // or a write was queued since the read began: the read shows the label as it was before it
      }
      if (takeLabel(s, image, info)) {  // another tab changed it since the list was loaded
        s.picker.setCurrent(s.multi ? (setOf(image) ?? []) : info.classId);
        scheduleSummary(s);
      }
      paintCurrent(s);
    },
    () => undefined,
  );
}

/**
 * Read the suggestion of the image on screen and show it (over the image, in the strip and in the Info tab).
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image of the queue (nobody has labeled it).
 * @returns {Promise<void>} resolves when it is shown (or there is none).
 */
export async function loadSuggestion(s, image) {
  if (hiddenHeld(s, image)) {
    return;  // kept to measure: nothing is even read until the person presses "Show suggestion"
  }
  s.loadingSuggestion = image.id;
  let found = null;
  try {
    found = await s.suggestions.load(image.id, s.includeHeld);
  } finally {
    if (s.loadingSuggestion === image.id) {
      s.loadingSuggestion = null;
    }
    if (!s.signal.aborted && s.queue.current()?.id === image.id && !image.label) {
      if (found?.has_suggestion) {
        s.openSuggestion = found;
      }
      paintCurrent(s);  // with no suggestion too: the strip now says the image has no label
    }
  }
}

/**
 * Open the image now at a place of the queue (after one left it), or say that the list is done.
 * @param {Object} s - the state of the editor.
 * @param {number} index - the place.
 * @returns {Promise<void>} resolves when the image (or the empty state) is shown.
 */
export function openAt(s, index) {
  return openNear(s, index, showImage);
}

/**
 * Go to an image that is in the queue (used after a conflict, an error or an undo).
 * @param {Object} s - the state of the editor.
 * @param {string} imageId - the image id.
 */
export function goTo(s, imageId) {
  const index = s.queue.indexOfId(imageId);
  if (index !== -1 && index !== s.queue.index()) {
    s.queue.select(index);
  }
}

/**
 * Open the next image, or say that the queue ended.
 * @param {Object} s - the state of the editor.
 */
export async function advance(s) {
  if (await s.queue.move(1)) {
    return;
  }
  if (s.filter.kind === "review") {
    if (s.queue.state().total === 0) {
      showReviewEmpty();
    } else {
      showNote(s, t("ui.review.end", { count: formatNumber(s.queue.state().total) }), { label: t("ui.label.end.reload"), onClick: () => s.queue.reload(s.filter) });
    }
    return;
  }
  showEnd(s);
}

/**
 * Open the Label screen on another job of the same task.
 * @param {Object} s - the state of the editor.
 * @param {number} job - the job number.
 */
export function goToJob(s, job) {
  window.location.hash = sectionHref("label", s.scope.task, job);
}

/**
 * Open the Label screen on another scope (the Task and Job selects of the header) and keep it for next time.
 * @param {Object} s - the state of the editor.
 * @param {{task: number|null, job: number|null}} next - the scope chosen.
 */
export function changeScope(s, next) {
  writeSetting(s.scopeMemory, formatScope(next));
  window.location.hash = sectionHref("label", next.task, next.job);
}

/**
 * Put the cursor in the class search (optionally with a letter already typed); the Classes tab opens first when
 * another tab is in front, so the search is never typed into a hidden panel.
 * @param {Object} s - the state of the editor.
 * @param {string} [seed=""] - the first typed character.
 */
export function openSearch(s, seed = "") {
  if (s.tabs.current() !== "classes") {
    s.tabs.show("classes");
  }
  s.picker.focusSearch(seed);
}

/**
 * Open or close the queue of images (the choice is kept in this browser).
 * @param {Object} s - the state of the editor.
 * @param {boolean} open - true to show the queue.
 */
export function setQueueOpen(s, open) {
  s.queueOpen = open;
  writeSetting(QUEUE_KEY, open ? "open" : "closed");
  q(s, "#label-layout").dataset.queue = open ? "open" : "closed";
  q(s, "#label-queue-panel").hidden = !open;
  s.rail.setPressed("queue", open);
  s.rail.setLabel("queue", open ? "ui.label.queue.hide" : "ui.label.queue.show");
  if (open) {
    s.queue.reveal();
  }
}
