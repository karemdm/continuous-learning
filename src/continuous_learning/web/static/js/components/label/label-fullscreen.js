/**
 * Full screen on the Label screen, for large images: the button at the end of the zoom group (and `F` on the screens
 * of boxes, polygons and masks; in a classification project a letter starts the search of a class) hides the app
 * menu, the top bar and the rows over the image, and asks the browser for real full screen. What the work needs
 * stays: the tools, the strip with the answers, the side panel, the bottom bar
 * with Mark complete, every shortcut, dialogs and messages. The same button, `F` or Esc leaves; an Esc that closes a
 * dialog or cancels a drawing does only that. Where the browser refuses full screen, the page still hides its bars.
 * It is not offered on a phone or a touch screen, where Draw mode already gives the whole screen.
 * @module components/label-fullscreen
 */

import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";

/** The text of the button by state and by whether F is its key. */
const FULL_TEXTS = {
  "enter-keyed": "ui.label.full.enter",
  "leave-keyed": "ui.label.full.leave",
  "enter-plain": "ui.label.full.enter_plain",
  "leave-plain": "ui.label.full.leave_plain",
};

/** The attribute of `<body>` that hides the bars around the Label workspace. */
export const FULL_ATTRIBUTE = "data-label-full";

/**
 * Tell whether the Label workspace is in full screen.
 * @returns {boolean} true while the bars are hidden.
 */
export function isFull() {
  return document.body.hasAttribute(FULL_ATTRIBUTE);
}

/**
 * Draw the button for the state: its icon, its name and whether it is pressed.
 * @param {HTMLButtonElement|null} button - the button, or null when the page has none.
 */
function paintButton(button) {
  if (!button) {
    return;
  }
  const on = isFull();
  const keyed = button.dataset.keyed !== "no";  // only a screen where F is this key names it
  const name = t(FULL_TEXTS[`${on ? "leave" : "enter"}-${keyed ? "keyed" : "plain"}`]);
  button.replaceChildren(icon(on ? "collapse" : "expand"));
  button.setAttribute("aria-pressed", String(on));
  button.setAttribute("aria-label", name);
  button.title = name;
}

/**
 * Say whether F is the key of full screen on this screen (not in a classification project, where a letter starts the
 * search of a class), so the button names it or not.
 * @param {HTMLButtonElement|null} button - the button, or null when the page has none.
 * @param {boolean} keyed - true when F toggles full screen.
 */
export function setFullKey(button, keyed) {
  if (button) {
    button.dataset.keyed = keyed ? "yes" : "no";
    paintButton(button);
  }
}

/**
 * Hide the bars and ask the browser for full screen (a refusal keeps the bars hidden all the same).
 * @param {HTMLButtonElement|null} button - the button to draw again.
 */
export function enterFull(button) {
  document.body.setAttribute(FULL_ATTRIBUTE, "");
  paintButton(button);
  const page = document.documentElement;
  if (typeof page.requestFullscreen === "function" && !document.fullscreenElement) {
    page.requestFullscreen().catch(() => undefined);
  }
  window.dispatchEvent(new Event("resize"));  // the canvas measures its new room
}

/**
 * Show the bars again and leave the full screen of the browser.
 * @param {HTMLButtonElement|null} button - the button to draw again.
 */
export function leaveFull(button) {
  const was = isFull();
  document.body.removeAttribute(FULL_ATTRIBUTE);
  paintButton(button);
  if (document.fullscreenElement && typeof document.exitFullscreen === "function") {
    document.exitFullscreen().catch(() => undefined);
  }
  if (was) {
    window.dispatchEvent(new Event("resize"));
  }
}

/**
 * Enter or leave full screen.
 * @param {HTMLButtonElement|null} [button] - the button to draw again (the one on the page when not given).
 */
export function toggleFull(button = document.querySelector("#label-full")) {
  if (isFull()) {
    leaveFull(button);
  } else {
    enterFull(button);
  }
}

/**
 * The browser left full screen (its own Esc or F11): show the bars again.
 * @param {HTMLButtonElement} button - the button.
 */
function onBrowserChange(button) {
  if (!document.fullscreenElement && isFull()) {
    leaveFull(button);
  }
}

/**
 * Leave on an Esc nothing else used (read once the key went through every listener of the page).
 * @param {HTMLButtonElement} button - the button.
 * @param {KeyboardEvent} event - the key.
 */
function leaveOnFreeEscape(button, event) {
  if (!event.defaultPrevented && isFull() && !document.fullscreenElement && !document.querySelector("dialog[open]")) {
    leaveFull(button);
  }
}

/**
 * Esc leaves when the browser did not take full screen; an Esc another part of the page already used (a dialog, a
 * drawing) does nothing here.
 * @param {HTMLButtonElement} button - the button.
 * @param {KeyboardEvent} event - the key.
 */
function onEscape(button, event) {
  if (event.key === "Escape" && isFull()) {
    setTimeout(() => leaveOnFreeEscape(button, event), 0);
  }
}

/**
 * Wire the button of the page: a click toggles, the browser leaving full screen and Esc leave, and leaving the page
 * (the signal) shows the bars again.
 * @param {HTMLButtonElement|null} button - the button (`#label-full`); nothing is wired when the page has none.
 * @param {AbortSignal} signal - aborts when the page goes away.
 */
export function mountFullscreen(button, signal) {
  if (!button) {
    return;
  }
  paintButton(button);
  button.addEventListener("click", () => toggleFull(button), { signal });
  document.addEventListener("fullscreenchange", () => onBrowserChange(button), { signal });
  document.addEventListener("keydown", (event) => onEscape(button, event), { signal });
  document.addEventListener("cl:language", () => paintButton(button), { signal });
  signal.addEventListener("abort", () => leaveFull(null), { once: true });
}
