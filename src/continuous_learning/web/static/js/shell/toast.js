/**
 * Toasts: short messages in the bottom corner. They disappear after 5 s, pause while the pointer or the
 * keyboard focus is on them, may offer one action (for example "Undo") and can always be dismissed.
 * The container `#toasts` has `role="status"` and `aria-live="polite"`, so they are announced.
 * @module shell/toast
 */

import { t } from "./i18n.js";
import { icon } from "./icons.js";

const WITH_ACTION = "toast-has-action";

const DEFAULT_MS = 5000;
const MAX_VISIBLE = 2;
const ANCHOR_GAP = 8;
/** The row of answers (Accept, Correct, Reject) of a review: on a phone it sticks above the bottom bar, where a toast would cover it. */
const ANSWER_ROW = ".label-current:has(.answer-buttons)";
/** The controls at the bottom of a side panel (a checkbox, a button under a list): the toasts stay above them. */
const FLOOR = "[data-toast-floor]";
/** A side panel narrower than this (in pixels) would wrap a toast into a column: the toasts go under the bar instead. */
const NARROW_PANEL = 340;
/** A window shorter than this (in pixels) keeps no free row for the toasts: the image takes the height instead. */
const SHORT_WINDOW = 900;
/** Set on the box of the target while it keeps a free row under the target for the toasts. */
const ROOM = "data-toast-room";

/**
 * Close a toast and stop its timer.
 * @param {{toast: HTMLElement, timer: number|null}} s - the state of the toast.
 */
function dismissToast(s) {
  window.clearTimeout(s.timer);
  s.toast.remove();
}

/**
 * Start (or start again) the time a toast stays; it never closes by itself when the timeout is 0.
 * @param {{timeout: number, remaining: number, startedAt: number, timer: number|null}} s - the state of the toast.
 */
function startToast(s) {
  s.startedAt = Date.now();
  if (s.timeout > 0) {
    s.timer = window.setTimeout(dismissToast, s.remaining, s);
  }
}

/**
 * Stop the time of a toast while the pointer or the focus is on it, keeping at least a second for after.
 * @param {{remaining: number, startedAt: number, timer: number|null}} s - the state of the toast.
 */
function pauseToast(s) {
  window.clearTimeout(s.timer);
  s.remaining = Math.max(1000, s.remaining - (Date.now() - s.startedAt));
}

/**
 * Give the top of the highest control at the bottom of a side panel, or the bottom of the panel when none shows.
 * @param {HTMLElement} side - the side panel.
 * @param {DOMRect} panel - its box.
 * @returns {number} the top, in pixels from the top of the window.
 */
function floorTop(side, panel) {
  const tops = [...side.querySelectorAll(FLOOR)].map((item) => item.getBoundingClientRect()).filter((box) => box.height > 0);
  return Math.min(panel.bottom, ...tops.map((box) => box.top));
}

/**
 * Give the last thing the box of `target` shows in its flow (the target itself, or a line under it such as the bar of
 * the suggestions and its hint).
 * @param {HTMLElement} target - the part of the page the toasts follow.
 * @returns {HTMLElement} the last shown element of its box that is not placed over the others.
 */
function lastInBox(target) {
  const shown = [...target.parentElement.children].filter((item) => item.getBoundingClientRect().height > 0);
  return shown.filter((item) => !["absolute", "fixed"].includes(getComputedStyle(item).position)).at(-1) ?? target;
}

/**
 * Place the toasts above `target`, left aligned with it, and above the answers of a review when they are in view.
 * A side panel that stands beside the target takes them instead: as wide as the panel and just above the controls
 * at its bottom (the elements with `data-toast-floor`), so they cover neither the image nor those controls. A panel
 * too narrow for a toast to read on one row (its list would be covered) leaves them under the target, as wide as
 * it: the box of the target keeps a free row at its end (`data-toast-room`) and they sit there, under the lines that
 * follow the target (the bar of the suggestions, its slider and its hint), so they cover neither the image, the
 * list, the controls of the target (Mark complete, Undo, the image number) nor those lines. A short window (under
 * `SHORT_WINDOW`) keeps no such row, which would cost the image its height: the toasts sit above the target there,
 * over the foot of the image, for the few seconds they stay.
 * @param {{target: HTMLElement, region: HTMLElement, side: HTMLElement|null}} s - the part of the page, the region
 *   of the toasts and the panel beside it (if any).
 */
function placeToasts(s) {
  const { target, region, side } = s;
  const box = target.getBoundingClientRect();
  const panel = side?.getBoundingClientRect();
  const aside = Boolean(panel && panel.width > 0 && panel.left >= box.right - 1);
  const beside = aside && panel.width >= NARROW_PANEL;
  const over = aside && !beside && window.innerHeight >= SHORT_WINDOW;
  region.classList.toggle("toasts-beside", beside);
  region.classList.toggle("toasts-over", over);
  // the box keeps a free row at its end for them: they never cover the bar, its slider or its hint
  target.parentElement.toggleAttribute(ROOM, over);
  if (beside) {
    region.style.setProperty("--toast-right", `${Math.round(Math.max(window.innerWidth - panel.right, ANCHOR_GAP))}px`);
    region.style.setProperty("--toast-width", `${Math.round(panel.width)}px`);
    region.style.setProperty("--toast-floor", `${Math.round(window.innerHeight - floorTop(side, panel) + ANCHOR_GAP)}px`);
  } else {
    region.style.removeProperty("--toast-right");
    region.style.removeProperty("--toast-floor");
    if (over) {
      region.style.setProperty("--toast-width", `${Math.round(box.width)}px`);
    } else {
      region.style.removeProperty("--toast-width");
    }
  }
  if (over) {
    region.style.setProperty("--toast-top", `${Math.round(lastInBox(target).getBoundingClientRect().bottom)}px`);  // in the free row
  } else {
    region.style.removeProperty("--toast-top");
  }
  region.style.setProperty("--toast-bottom", `${Math.round(window.innerHeight - box.top + ANCHOR_GAP)}px`);
  region.style.setProperty("--toast-left", `${Math.round(Math.max(box.left, ANCHOR_GAP))}px`);
  // the answers of a review in view (a phone keeps them above the bottom bar): the toasts stay above them
  const answers = document.querySelector(ANSWER_ROW)?.getBoundingClientRect();
  if (answers && answers.bottom > 0 && answers.top < window.innerHeight) {
    region.style.setProperty("--toast-lift", `${Math.round(window.innerHeight - answers.top + ANCHOR_GAP)}px`);
  } else {
    region.style.removeProperty("--toast-lift");
  }
}

/**
 * Show a toast.
 * @param {string} message - the (already translated) text.
 * @param {Object} [options] - how to show it.
 * @param {"info"|"ok"|"warn"|"error"} [options.kind="info"] - "ok", "warn" and "error" also start with a word,
 *   so the meaning never depends on colour alone.
 * @param {string} [options.actionLabel] - text of an action button, for example the translation of "Undo".
 * @param {Function} [options.onAction] - called when the action button is pressed (the toast then closes).
 * @param {number} [options.timeout=5000] - milliseconds on screen; 0 keeps it until it is closed.
 * @param {boolean} [options.plain=false] - no "Done"/"Error" word in front (the message is one whole sentence;
 *   the colour of the bar still says ok or error).
 * @param {string} [options.group] - a toast of the same group that is still on screen is replaced by this one, so a
 *   run of answers (accept, reject, accept...) leaves one message, not a stack over the controls.
 * @returns {HTMLElement} the toast element.
 */
export function showToast(message, { kind = "info", actionLabel, onAction, timeout = DEFAULT_MS, plain = false, group = "" } = {}) {
  const region = document.getElementById("toasts");
  const toast = document.createElement("div");
  toast.className = `toast toast-${kind}`;

  const text = document.createElement("p");
  text.className = "toast-message";
  if (!plain && (kind === "ok" || kind === "warn" || kind === "error")) {
    const word = document.createElement("span");
    word.className = "toast-kind";
    word.textContent = t(`ui.toast.${kind}`);
    text.append(word, " ");
  }
  text.append(message);
  toast.append(text);

  const s = { toast, timeout, remaining: timeout, startedAt: 0, timer: null };

  if (actionLabel && onAction) {
    const action = document.createElement("button");
    action.type = "button";
    action.className = "btn btn-tertiary";
    toast.classList.add(WITH_ACTION);
    action.textContent = actionLabel;
    action.addEventListener("click", () => {
      onAction();
      dismissToast(s);
    });
    toast.append(action);
  }
  const close = document.createElement("button");
  close.type = "button";
  close.className = "btn btn-icon btn-tertiary";
  close.setAttribute("aria-label", t("ui.toast.dismiss"));
  close.append(icon("close"));
  close.addEventListener("click", () => dismissToast(s));
  toast.append(close);

  toast.addEventListener("pointerenter", () => pauseToast(s));
  toast.addEventListener("pointerleave", () => startToast(s));
  toast.addEventListener("focusin", () => pauseToast(s));
  toast.addEventListener("focusout", () => startToast(s));

  if (group) {
    toast.dataset.group = group;
    region.querySelectorAll(`.toast[data-group="${group}"]`).forEach((older) => older.remove());
  }
  region.append(toast);
  // under the bar below the image one row is all there is room for: the newest replaces the older one
  const room = region.classList.contains("toasts-over") ? 1 : MAX_VISIBLE;
  while (region.children.length > room) {
    region.firstElementChild.remove();
  }
  startToast(s);
  return toast;
}

/**
 * Close the toasts that offer an action (Undo): the screen they belong to went away, so the action would change
 * something the person no longer sees.
 */
export function dismissActionToasts() {
  document.querySelectorAll(`#toasts .${WITH_ACTION}`).forEach((toast) => toast.remove());
}

/**
 * Close the toasts of some groups: they were raised about something (an image) that is no longer on screen.
 * @param {string[]} groups - the groups (the `group` option of `showToast`).
 */
export function dismissToastGroups(groups) {
  document.querySelectorAll("#toasts .toast[data-group]").forEach((toast) => {
    if (groups.includes(toast.dataset.group)) {
      toast.remove();
    }
  });
}

/**
 * Keep the toasts above a part of the page (the bottom bar of a workspace) instead of in the corner, left aligned
 * with it, so they never hide its controls; with a side panel beside it they go over the panel, above its bottom controls.
 * @param {HTMLElement} target - the element the toasts stay above.
 * @param {AbortSignal} signal - aborted when the page goes away; the corner position comes back.
 * @param {HTMLElement|null} [side] - the panel beside the target, where the toasts go when there is room for it.
 */
export function anchorToasts(target, signal, side = null) {
  const region = document.getElementById("toasts");
  const place = placeToasts.bind(null, { target, region, side });
  region.classList.add("toasts-anchored");
  place();
  window.addEventListener("resize", place);
  document.addEventListener("scroll", place, { capture: true, passive: true });
  const observer = new ResizeObserver(place);
  observer.observe(target);
  observer.observe(target.parentElement);  // a line under the target that grows (its hint wraps) moves the free row
  // the target can move without changing size (the bar below it grows a row): place again for each new toast
  const arrivals = new MutationObserver(place);
  arrivals.observe(region, { childList: true });
  // a line under the target that shows or hides (the bar of the suggestions) moves the free row
  arrivals.observe(target.parentElement, { subtree: true, attributeFilter: ["hidden"] });
  signal.addEventListener(
    "abort",
    () => {
      window.removeEventListener("resize", place);
      document.removeEventListener("scroll", place, { capture: true });
      observer.disconnect();
      arrivals.disconnect();
      region.classList.remove("toasts-anchored", "toasts-beside", "toasts-over");
      target.parentElement?.removeAttribute(ROOM);
      region.style.removeProperty("--toast-right");
      region.style.removeProperty("--toast-width");
      region.style.removeProperty("--toast-floor");
      region.style.removeProperty("--toast-bottom");
      region.style.removeProperty("--toast-top");
      region.style.removeProperty("--toast-lift");
      region.style.removeProperty("--toast-left");
    },
    { once: true },
  );
}
