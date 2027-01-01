/**
 * The navigation of the box Label screen: the image on screen, the queue panel, the tool, the class, the fill, the next type and the empty state of a list.
 * @module components/boxes/box-nav
 */

import { api, errorText, quietly } from "../../shell/api.js";
import { sectionHref } from "../../shell/current-project.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { writeSetting } from "../../shell/store.js";
import { dismissToastGroups, showToast } from "../../shell/toast.js";
import { chooseType } from "../../shell/types.js";
import { isIssues } from "../geometry-filter.js";
import { readIssues } from "../geometry-strip.js";
import { isChecking, openNear, showCheckEnd } from "../label/label-check.js";
import { TOOLS } from "../label/label-tools.js";
import { emptyList } from "../review/review-empty.js";
import { ANSWER_TOASTS, UNDO_TOAST_MS } from "../label/label-config.js";
import { nextOpacity } from "./box-editor.js";
import { dropPendingCopies } from "./box-copy.js";
import { chooseReview, refreshSummary, showAllClasses } from "./box-data.js";
import { announce, goTo, paintButtons, paintCurrent, paintQueue, paintSave, paintShapes } from "./box-paint.js";
import { paintCanvasKeys } from "./box-strip.js";
import { DRAW_HINT, QUEUE_KEY } from "./box-state.js";

const PRELOAD_AHEAD = 2;
/** A phone screen, where the first pick of the brush says that a bigger screen is easier. */
const PHONE = "(max-width: 767px)";
/** The title of the empty state of each list (To label: when suggestions wait for review). */
const EMPTY_TITLES = { to_label: "ui.boxes.empty.held.title", review: "ui.boxes.empty.title.review", labeled: "ui.boxes.empty.title.labeled", status: "ui.boxes.empty.title.status" };
const IMAGE_TOAST_GROUPS = [ANSWER_TOASTS, "review-notice", "complete-pending"];  // toasts that belong to the image they were raised on

/** The buttons of the bar under the image: a click on one gives the keys back to the image. */
const BAR_BUTTONS = "#label-first, #label-prev, #label-next, #label-last, #label-zoom-in, #label-zoom-out, #label-fit, #label-undo, #label-redo, #label-clear, #label-complete";

/**
 * A click on a button of the bar under the image: the focus goes to the image, so Enter (add a box) and Space (move
 * the image) act on the image and do not press that button again, for example Mark complete on the next image. A
 * press made with the keyboard (no click count) keeps the focus where the person put it.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {MouseEvent} event - the click, on the bar or inside it.
 */
export function keysBackToImage(s, event) {
  if (event.detail > 0 && event.target.closest?.(BAR_BUTTONS)) {
    s.canvas.element.focus({ preventScroll: true });
  }
}

/**
 * Tell whether the person may move to another image: a polygon being drawn is kept, with a word on how to finish it.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {boolean} false while a polygon is being drawn.
 */
export function canLeave(s) {
  if (s.shaped && s.editor.drawing()) {
    showToast(t("ui.shapes.draft_open"), { group: "draft-open" });
    return false;
  }
  return true;
}

/**
 * Open an image of the queue on screen with its boxes.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {number} index - its position (-1 when the queue is empty).
 * @param {Object|null} image - the image.
 */
export function showImage(s, index, image) {
  dropPendingCopies(s, image ? image.id : null);  // a copy nobody edited or kept was never saved: leaving drops it
  paintQueue(s);
  s.q("#label-note").hidden = true;
  delete s.q("#label-note").dataset.kind;
  dismissToastGroups(IMAGE_TOAST_GROUPS);  // what was said about the previous image is not about this one
  s.q("#label-name").textContent = image ? image.name : "";
  s.q("#label-name").title = image ? image.name : "";
  s.q("#label-sep").hidden = !image;
  // nothing is saved before an image is on screen, and a write of the previous image says nothing here: only a change made on this image (or an error) shows
  s.q("#label-save").hidden = !image || s.q("#label-save").dataset.state !== "error";
  s.q("#label-dimensions").textContent = image ? t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }) : "";
  s.frames?.show(image);
  s.tracks?.load(image);  // the tracks of its video, for the Track of a selected box
  s.selectedId = null;
  s.selectedIds = [];
  s.editor.setBoxes([]);
  readIssues(s, image ? image.id : null);  // the strip of the geometry checks waits for the issues of this image
  s.review.clear();
  s.shapes.resetView();
  paintShapes(s);
  paintCurrent(s);
  showEmptyState(s, null);
  if (!image) {
    s.canvas.fit();
    s.q("#label-canvas").classList.add("is-empty");
    showListEmpty(s);
    return;
  }
  s.q("#label-canvas").classList.remove("is-empty");
  s.editor.setImage(image.width, image.height);
  s.editor.segmentImage?.(image.id, s.queue.itemAt(index + 1)?.id ?? null);
  s.review.setImage(image.width, image.height);
  s.review.open(image.id);
  s.errorLayer.refresh();
  s.canvas.show({ thumb: `/api/images/${image.id}/thumb`, screen: `/api/images/${image.id}/screen`, src: `/api/images/${image.id}/view`, alt: image.name, width: image.width, height: image.height });
  for (let step = 1; step <= PRELOAD_AHEAD; step += 1) {
    const next = s.queue.itemAt(index + step);
    if (next) {
      s.canvas.preload(`/api/images/${next.id}/screen`);
      quietly(s.session.load(next.id));
      s.review.prefetch(next.id);
    }
  }
  s.session.load(image.id).then(
    (state) => {
      if (s.signal.aborted || s.queue.current()?.id !== image.id) {
        return;
      }
      s.editor.setBoxes(state.boxes, s.session.seen(image.id));
      s.queue.setBoxes(image.id, { boxes: state.boxes.length, complete: state.complete, status: state.status });
      paintShapes(s);
      paintCurrent(s);
    },
    (error) => (error?.code === "image_not_found" ? imageGone(s, image.id, error) : paintSave(s, "error", error)),
  );
}

/**
 * Take out of the list an image that left the project (moved to the trash in another tab or in Data): the toast
 * says it in full, and the next image opens in its place when it was the one on screen.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 * @param {Error} error - the answer that said it is gone.
 */
export function imageGone(s, imageId, error) {
  showToast(t("ui.label.save.failed", { reason: errorText(error) }), { kind: "error", plain: true, group: "image-gone", timeout: 10000 });
  const removed = s.queue.remove(imageId);
  if (removed?.wasCurrent) {
    openNear(s, removed.index, showImage);
  }
  refreshSummary(s);
}

/**
 * Open or close the queue of images.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {boolean} open - true to show it.
 */
export function setQueueOpen(s, open) {
  s.queueOpen = open;
  writeSetting(QUEUE_KEY, open ? "open" : "closed");
  s.q("#label-layout").dataset.queue = open ? "open" : "closed";
  s.q("#label-queue-panel").hidden = !open;
  s.rail.setPressed("queue", open);
  s.rail.setLabel("queue", open ? "ui.label.queue.hide" : "ui.label.queue.show");
  if (open) {
    s.queue.reveal();
  }
}

/**
 * Choose a tool of the rail.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {"select"|"box"|"polygon"|"brush"|"eraser"|"segment"|"pan"} tool - the tool.
 */
export function setTool(s, tool) {
  s.editor.setTool(tool);
  if (s.rail.element.contains(document.activeElement)) {
    s.canvas.element.focus({ preventScroll: true });  // a tool picked on the rail: Enter and Esc then act on the image
  }
  if (s.shaped && s.editor.brush.active() && !s.brushHinted && !s.draw?.isOpen() && window.matchMedia(PHONE).matches) {  // Draw mode is the way to paint with a finger
    s.brushHinted = true;  // once: painting works on a phone, it is only easier on a bigger screen
    showToast(t("ui.brush.phone_hint"), { timeout: UNDO_TOAST_MS, group: DRAW_HINT });
  }
  s.draw?.setTool(tool);
  for (const item of TOOLS[s.project.type] ?? []) {
    s.rail.setPressed(item.id, item.id === tool);
  }
  s.canvas.element.dataset.tool = tool;
  paintCanvasKeys(s);  // the keys of the image depend on the tool
}

/**
 * Make a class the current one (new boxes take it) and give it to the selected box.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{id: string}} item - the class.
 */
export function chooseClass(s, item) {
  s.currentId = item.id;
  s.picker.setCurrent(item.id);
  s.draw.closeSheet();
  if (!s.editor.setClassOfSelected(item.id)) {
    paintCurrent(s);
  }
}

/**
 * Cycle the fill of the boxes (O) and keep it for the project.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function cycleFill(s) {
  s.fill = nextOpacity(s.fill);
  writeSetting(s.fillKey, String(s.fill));
  s.editor.setFill(s.fill);
  paintButtons(s);
  announce(s, s.say("ui.boxes.fill", { value: formatNumber(s.fill) }));
}

/**
 * Go to the next annotation type of the project (T).
 * @param {Object} s - the state of the screen (`createState`).
 */
export function nextType(s) {
  const list = s.project.typeList ?? [];
  if (list.length < 2) {
    return;
  }
  const at = list.findIndex((item) => item.id === s.project.type);
  chooseType(s.project.id, list[(at + 1) % list.length].id);
  s.restart();
}

/**
 * Give the part of the image that is visible in the panel, relative to the image.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {{x: number, y: number, w: number, h: number}} the visible rectangle.
 */
export function visible(s) {
  const frame = s.canvas.layer("labels").getBoundingClientRect();
  const view = s.canvas.element.getBoundingClientRect();
  const x = Math.max(0, (view.left - frame.left) / frame.width);
  const y = Math.max(0, (view.top - frame.top) / frame.height);
  const right = Math.min(1, (view.right - frame.left) / frame.width);
  const bottom = Math.min(1, (view.bottom - frame.top) / frame.height);
  return { x, y, w: Math.max(0, right - x), h: Math.max(0, bottom - y) };
}

/**
 * Show the empty state of the list in place of the stage (a title, one sentence, the one button that helps and a
 * link), or hide it; the rail, the bar and the toolbar of an image are hidden with it.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{title: string, text: string, action: {label: string, onClick: Function}|null, link: {label: string, href: string}|null}|null} content - what to
 *   say (with no button when `action` is null), or null to hide the empty state.
 */
export function showEmptyState(s, content) {
  s.q("#label-layout").toggleAttribute("data-empty", content !== null);
  s.q("#label-empty-state").hidden = content === null;
  if (content === null) {
    return;
  }
  s.q("#label-empty-state-title").hidden = false;
  s.q("#label-empty-state-title").textContent = content.title;
  s.q("#label-empty-state-text").textContent = content.text;
  const button = s.q("#label-empty-state-action");
  button.hidden = content.action === null;
  button.textContent = content.action?.label ?? "";
  button.onclick = content.action?.onClick ?? null;
  const link = s.q("#label-empty-state-link");
  link.hidden = content.link === null;
  if (content.link !== null) {
    link.textContent = content.link.label;
    link.setAttribute("href", content.link.href);
  }
}

/**
 * Do what the button of an empty list says: learn, suggest on the new images, show all classes or choose another segment.
 * @param {Object} s - the state of the editor.
 * @param {{next: Object|null}} empty - the answer of `emptyList`.
 */
function followEmpty(s, empty) {
  if (empty.next === null) {
    s.learn.button.querySelector("button")?.focus();
  } else if (empty.next.suggest) {
    void s.learn.suggest();
  } else if (empty.next.classes) {
    showAllClasses(s);
  } else {
    chooseReview(s, empty.next);
  }
}

/**
 * Say why the list is empty, with the one button that helps: an empty To label points to the suggestions waiting
 * for review, then names the images kept to measure as the reason, and with nothing kept says that everything is
 * labelled.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function showListEmpty(s) {
  if (isChecking(s)) {
    showCheckEnd(s);
    return;
  }
  if (isIssues(s)) {
    const back = () => chooseReview(s, { segment: "labeled", level: null });
    showEmptyState(s, { title: t("ui.checks.empty.title"), text: t("ui.checks.empty.text"), action: { label: t("ui.checks.empty.action"), onClick: back }, link: null });
    return;
  }
  const names = s.classIds.map((id) => s.byId.get(id)?.name).filter(Boolean);
  const held = s.counts?.held_back ?? 0;
  const link = { label: s.say("ui.boxes.empty.import_more"), href: sectionHref("data") };
  // suggestions waiting for review come before the images kept to measure: they are the next step
  if (names.length === 0 && s.filter.kind === "to_label" && (s.counts?.to_review ?? 0) === 0) {
    if (!s.includeHeld && held > 0) {
      showEmptyState(s, {
        title: s.say("ui.boxes.empty.held.title"),
        text: s.say("ui.boxes.empty.held.text", { count: held }),
        action: { label: s.say("ui.boxes.empty.held.action"), onClick: () => chooseReview(s, { segment: "review", level: null, includeReference: true }) },
        link,
      });
    } else {
      showEmptyState(s, {
        title: s.say("ui.boxes.empty.done.title"),
        text: s.say("ui.boxes.empty.done.text"),
        action: { label: s.say("ui.boxes.empty.done.action"), onClick: () => goTo(sectionHref("data")) },
        link: null,
      });
    }
    return;
  }
  const empty = emptyList({ kind: s.filter.kind, hasModel: s.loadedModel !== null, level: s.filter.level ?? null, includeHeld: s.includeHeld, review: s.counts, waiting: s.summary?.unlabeled ?? 0, classNames: names, status: s.filter.status?.[0] ?? null, words: s.say, unseen: s.learn.unseen() });
  showEmptyState(s, {
    title: t(EMPTY_TITLES[s.filter.kind] ?? "ui.boxes.empty.title.other"),
    text: empty.text,
    action: { label: empty.label, onClick: () => followEmpty(s, empty) },
    link: null,
  });
}
