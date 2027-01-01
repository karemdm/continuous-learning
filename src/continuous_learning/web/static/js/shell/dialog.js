/**
 * Modal dialogs on the native `<dialog>` element.
 *
 * Every dialog has a title and an "X" button, closes with Esc and with a click on the backdrop, keeps the Tab key
 * inside, and gives the focus back to the element that opened it. A dialog with actions also has a "Close" text
 * button beside them (the way out of the question); a dialog with none has the "X" alone and no footer.
 * Only one is open at a time: opening another closes the first. On phones the CSS shows it as a bottom sheet.
 * @module shell/dialog
 */

import { t } from "./i18n.js";
import { icon } from "./icons.js";
import { guarded, SKIPPED } from "./in-flight.js";

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select, textarea, [tabindex]:not([tabindex="-1"])';

let active = null;
let counter = 0;

/**
 * Build a button.
 * @param {string} label - visible text.
 * @param {string} kind - the CSS class suffix: "primary", "secondary", "danger" or "tertiary".
 * @returns {HTMLButtonElement} the button.
 */
function makeButton(label, kind) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = `btn btn-${kind}`;
  button.textContent = label;
  return button;
}

/**
 * Keep the Tab key inside the dialog.
 * @param {KeyboardEvent} event - the key press.
 * @param {HTMLDialogElement} dialog - the open dialog.
 */
function trapTab(event, dialog) {
  if (event.key !== "Tab") {
    return;
  }
  const items = [...dialog.querySelectorAll(FOCUSABLE)];
  const first = items[0];
  const last = items[items.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
}

/**
 * Remove a dialog and run its clean-up, the first time only.
 * @param {{dialog: HTMLDialogElement, onClosed: Function, done: boolean}} state - the dialog and its clean-up.
 */
function finishClose(state) {
  if (!state.done) {
    state.done = true;
    state.dialog.remove();
    state.onClosed();
  }
}

/**
 * Close a dialog and run its clean-up once, whether or not the browser fires the `close` event (the built-in
 * browser of the desktop app does not always fire it). The clean-up also runs when Esc cancels the dialog.
 * @param {HTMLDialogElement} dialog - the dialog to watch.
 * @param {Function} onClosed - the clean-up: remove the dialog, give the focus back, tell the caller.
 * @returns {Function} a function that closes the dialog and runs the clean-up at once.
 */
export function closeAndClean(dialog, onClosed) {
  const state = { dialog, onClosed, done: false };
  dialog.addEventListener("close", () => finishClose(state));
  dialog.addEventListener("cancel", () => setTimeout(() => !dialog.open && finishClose(state), 0));
  return () => {
    dialog.close();
    finishClose(state);
  };
}

/**
 * Close the dialog that is open, if any (the page changed under it, for example with the browser's Back button).
 */
export function closeOpenDialog() {
  active?.close();
}

/**
 * Press the primary button of the open dialog when Enter is pressed in a field.
 * @param {KeyboardEvent} event - the key event of the field.
 */
export function confirmOnEnter(event) {
  if (event.key === "Enter") {
    event.preventDefault();
    document.querySelector("dialog[open] .dialog-foot .btn-primary")?.click();
  }
}

/**
 * Open a modal dialog.
 * @param {Object} options - what to show.
 * @param {string} options.title - the (already translated) title.
 * @param {Node|string} options.body - the content: a node, or text.
 * @param {Array<{label: string, kind?: string, start?: boolean, onClick?: Function}>} [options.actions] - the
 *   buttons after "Close", in this order, so the primary one is listed last and sits last in the footer; `start`
 *   puts a button (Back) at the start of the footer. A handler (sync or async) that returns `false` keeps the dialog
 *   open. While a handler runs a second press of its button is ignored (`in-flight.js`), even when the form check
 *   turns the button on again, so a double click cannot send twice.
 * @param {string} [options.initialFocus] - CSS selector of the element that gets the focus (default: the
 *   first control of the body, else the first button).
 * @param {Function} [options.onClose] - called once when the dialog has closed, by any means.
 * @param {boolean} [options.closeButton] - show the "Close" text button: by default only when there are `actions`
 *   (a real way out beside them); a dialog with a Back button leaves it out (the "X" and Esc still close it).
 * @returns {{element: HTMLDialogElement, close: Function}} the dialog and a function that closes it.
 */
export function openDialog({ title, body, actions = [], initialFocus, onClose, closeButton = actions.length > 0 }) {
  if (active) {
    active.close();
  }
  const opener = document.activeElement;
  const dialog = document.createElement("dialog");
  dialog.className = "dialog";
  const titleId = `dialog-title-${++counter}`;
  dialog.setAttribute("aria-labelledby", titleId);

  const head = document.createElement("div");
  head.className = "dialog-head";
  const heading = document.createElement("h2");
  heading.className = "dialog-title";
  heading.id = titleId;
  heading.textContent = title;
  const closeX = makeButton("", "secondary");
  closeX.classList.add("btn-icon");
  closeX.append(icon("close"));
  closeX.setAttribute("aria-label", t("ui.close"));
  head.append(heading, closeX);

  const content = document.createElement("div");
  content.className = "dialog-body";
  content.append(body);

  const foot = document.createElement("div");
  foot.className = "dialog-foot";
  const close = closeAndClean(dialog, () => {
    if (active?.element === dialog) {
      active = null;
    }
    if (opener instanceof HTMLElement && opener.isConnected) {
      opener.focus();
    }
    onClose?.();
  });

  const closeText = makeButton(t("ui.close"), "secondary");
  if (closeButton) {
    foot.append(closeText);  // Close first: the primary action is always the last button
  }
  for (const item of actions) {
    const button = makeButton(item.label, item.kind ?? "primary");
    button.classList.toggle("dialog-foot-start", Boolean(item.start));
    button.addEventListener("click", async () => {
      button.disabled = true;
      let outcome;
      try {
        outcome = await guarded(item, () => item.onClick?.());
      } finally {
        button.disabled = false;
      }
      if (outcome !== false && outcome !== SKIPPED) {
        close();
      }
    });
    foot.append(button);
  }

  closeX.addEventListener("click", close);
  closeText.addEventListener("click", close);
  dialog.addEventListener("keydown", (event) => trapTab(event, dialog));
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {  // a click on the backdrop lands on the dialog element itself
      close();
    }
  });
  dialog.append(head, content);
  if (closeButton || actions.length > 0) {
    dialog.append(foot);
  }
  document.body.append(dialog);
  dialog.showModal();
  const first = (initialFocus && content.querySelector(initialFocus)) || content.querySelector(FOCUSABLE);
  first?.focus();
  active = { element: dialog, close };
  return active;
}

/**
 * Keep the answer of the action of a question (see `askDialog`).
 * @param {{answer: *}} state - the question: the answer so far.
 * @param {Function} answer - gives the answer; `false` means there is none yet.
 * @returns {false|undefined} false keeps the dialog open.
 */
function takeAnswer(state, answer) {
  const value = answer();
  if (value === false) {
    return false;
  }
  state.answer = value;
  return undefined;
}

/**
 * Ask a question in a dialog with one action, and give the answer once the dialog has closed.
 * @param {Object} options - `title`, `body` and `initialFocus` as in `openDialog`, and:
 * @param {{label: string, kind?: string}} options.action - the button that answers.
 * @param {Function} [options.answer] - gives the answer when the button is pressed (true by default); `false` keeps
 *   the dialog open (a box still to tick, for example).
 * @param {*} [options.none=false] - the answer when the dialog closes without the button.
 * @returns {Promise<*>} the answer.
 */
export function askDialog({ action, answer = () => true, none = false, ...options }) {
  const state = { answer: none };
  return new Promise((resolve) => {
    const actions = [{ ...action, onClick: () => takeAnswer(state, answer) }];
    openDialog({ ...options, actions, onClose: () => resolve(state.answer) });
  });
}
