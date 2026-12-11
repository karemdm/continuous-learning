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
const MAX_VISIBLE = 4;
const ANCHOR_GAP = 8;
/** The row of answers (Accept, Correct, Reject) of a review: on a phone it sticks above the bottom bar, where a toast would cover it. */
const ANSWER_ROW = ".label-current:has(.answer-buttons)";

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

  let timer = null;
  let remaining = timeout;
  let startedAt = 0;
  const dismiss = () => {
    window.clearTimeout(timer);
    toast.remove();
  };
  const start = () => {
    startedAt = Date.now();
    if (timeout > 0) {
      timer = window.setTimeout(dismiss, remaining);
    }
  };
  const pause = () => {
    window.clearTimeout(timer);
    remaining = Math.max(1000, remaining - (Date.now() - startedAt));
  };

  if (actionLabel && onAction) {
    const action = document.createElement("button");
    action.type = "button";
    action.className = "btn btn-tertiary";
    toast.classList.add(WITH_ACTION);
    action.textContent = actionLabel;
    action.addEventListener("click", () => {
      onAction();
      dismiss();
    });
    toast.append(action);
  }
  const close = document.createElement("button");
  close.type = "button";
  close.className = "btn btn-icon btn-tertiary";
  close.setAttribute("aria-label", t("ui.toast.dismiss"));
  close.append(icon("close"));
  close.addEventListener("click", dismiss);
  toast.append(close);

  toast.addEventListener("pointerenter", pause);
  toast.addEventListener("pointerleave", start);
  toast.addEventListener("focusin", pause);
  toast.addEventListener("focusout", start);

  if (group) {
    toast.dataset.group = group;
    region.querySelectorAll(`.toast[data-group="${group}"]`).forEach((older) => older.remove());
  }
  region.append(toast);
  while (region.children.length > MAX_VISIBLE) {
    region.firstElementChild.remove();
  }
  start();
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
 * with it, so they never hide its controls.
 * @param {HTMLElement} target - the element the toasts stay above.
 * @param {AbortSignal} signal - aborted when the page goes away; the corner position comes back.
 */
export function anchorToasts(target, signal) {
  const region = document.getElementById("toasts");
  const place = () => {
    const box = target.getBoundingClientRect();
    region.style.setProperty("--toast-bottom", `${Math.round(window.innerHeight - box.top + ANCHOR_GAP)}px`);
    region.style.setProperty("--toast-left", `${Math.round(Math.max(box.left, ANCHOR_GAP))}px`);
    // the answers of a review in view (a phone keeps them above the bottom bar): the toasts stay above them
    const answers = document.querySelector(ANSWER_ROW)?.getBoundingClientRect();
    if (answers && answers.bottom > 0 && answers.top < window.innerHeight) {
      region.style.setProperty("--toast-lift", `${Math.round(window.innerHeight - answers.top + ANCHOR_GAP)}px`);
    } else {
      region.style.removeProperty("--toast-lift");
    }
  };
  region.classList.add("toasts-anchored");
  place();
  window.addEventListener("resize", place);
  document.addEventListener("scroll", place, { capture: true, passive: true });
  const observer = new ResizeObserver(place);
  observer.observe(target);
  // the target can move without changing size (the bar below it grows a row): place again for each new toast
  const arrivals = new MutationObserver(place);
  arrivals.observe(region, { childList: true });
  signal.addEventListener(
    "abort",
    () => {
      window.removeEventListener("resize", place);
      document.removeEventListener("scroll", place, { capture: true });
      observer.disconnect();
      arrivals.disconnect();
      region.classList.remove("toasts-anchored");
      region.style.removeProperty("--toast-bottom");
      region.style.removeProperty("--toast-lift");
      region.style.removeProperty("--toast-left");
    },
    { once: true },
  );
}
