/**
 * Toasts: short messages in the bottom corner. They disappear after 5 s, pause while the pointer or the
 * keyboard focus is on them, may offer one action (for example "Undo") and can always be dismissed.
 * The container `#toasts` has `role="status"` and `aria-live="polite"`, so they are announced.
 * @module shell/toast
 */

import { t } from "./i18n.js";

const DEFAULT_MS = 5000;
const MAX_VISIBLE = 4;

/**
 * Show a toast.
 * @param {string} message - the (already translated) text.
 * @param {Object} [options] - how to show it.
 * @param {"info"|"ok"|"error"} [options.kind="info"] - "ok" and "error" also start with a word, so the
 *   meaning never depends on colour alone.
 * @param {string} [options.actionLabel] - text of an action button, for example the translation of "Undo".
 * @param {Function} [options.onAction] - called when the action button is pressed (the toast then closes).
 * @param {number} [options.timeout=5000] - milliseconds on screen.
 * @returns {HTMLElement} the toast element.
 */
export function showToast(message, { kind = "info", actionLabel, onAction, timeout = DEFAULT_MS } = {}) {
  const region = document.getElementById("toasts");
  const toast = document.createElement("div");
  toast.className = `toast toast-${kind}`;

  const text = document.createElement("p");
  text.className = "toast-message";
  if (kind === "ok" || kind === "error") {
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
    timer = window.setTimeout(dismiss, remaining);
  };
  const pause = () => {
    window.clearTimeout(timer);
    remaining = Math.max(1000, remaining - (Date.now() - startedAt));
  };

  if (actionLabel && onAction) {
    const action = document.createElement("button");
    action.type = "button";
    action.className = "btn btn-tertiary";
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
  close.textContent = "×";
  close.addEventListener("click", dismiss);
  toast.append(close);

  toast.addEventListener("pointerenter", pause);
  toast.addEventListener("pointerleave", start);
  toast.addEventListener("focusin", pause);
  toast.addEventListener("focusout", start);

  region.append(toast);
  while (region.children.length > MAX_VISIBLE) {
    region.firstElementChild.remove();
  }
  start();
  return toast;
}
