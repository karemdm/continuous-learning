/**
 * A popover: a button that opens a floating panel next to it (the project switcher, the activity list, the
 * overflow menu of the top bar, the "More" sheet of the phone).
 *
 * The button has `aria-expanded`; Esc closes the panel and gives the focus back to the button, a click or the focus
 * leaving the wrapper closes it, and Up and Down move between the items (elements with the class `popover-item`).
 * @module components/popover
 */

/**
 * The items of the panel that can be reached.
 * @param {HTMLElement} panel - the floating panel.
 * @returns {HTMLElement[]} the enabled `popover-item` elements.
 */
function panelItems(panel) {
  return [...panel.querySelectorAll(".popover-item:not([disabled])")];
}

/**
 * Close the panel.
 * @param {Object} pop - the parts: `button`, `panel`, `onClose` and `onOutside`.
 * @param {boolean} refocus - give the focus back to the button.
 */
function closePanel(pop, refocus) {
  if (pop.panel.hidden) {
    return;
  }
  pop.panel.hidden = true;
  pop.button.setAttribute("aria-expanded", "false");
  document.removeEventListener("pointerdown", pop.onOutside);
  pop.onClose?.();
  if (refocus) {
    pop.button.focus();
  }
}

/**
 * Close the panel when a click lands outside the wrapper.
 * @param {Object} pop - the parts (see `closePanel`), with `wrapper`.
 * @param {Event} event - the pointer event.
 */
function closeOnOutside(pop, event) {
  if (!pop.wrapper.contains(event.target)) {
    closePanel(pop, false);
  }
}

/**
 * Close the panel when the focus leaves the wrapper.
 * @param {Object} pop - the parts (see `closePanel`), with `wrapper`.
 * @param {FocusEvent} event - the focusout event.
 */
function closeOnFocusLeave(pop, event) {
  if (event.relatedTarget && !pop.wrapper.contains(event.relatedTarget)) {
    closePanel(pop, false);
  }
}

/**
 * Open the panel and focus its first item.
 * @param {Object} pop - the parts (see `closePanel`), with `onOpen`.
 */
function openPanel(pop) {
  pop.onOpen();
  pop.panel.hidden = false;
  pop.button.setAttribute("aria-expanded", "true");
  document.addEventListener("pointerdown", pop.onOutside);
  panelItems(pop.panel)[0]?.focus();
}

/**
 * Close with Esc and move between the items with the arrow keys, Home and End.
 * @param {Object} pop - the parts (see `closePanel`).
 * @param {KeyboardEvent} event - the key pressed inside the wrapper.
 */
function handlePopoverKey(pop, event) {
  if (pop.panel.hidden) {
    return;
  }
  if (event.key === "Escape") {
    event.preventDefault();
    event.stopPropagation();
    closePanel(pop, true);
    return;
  }
  const list = panelItems(pop.panel);
  const index = list.indexOf(document.activeElement);
  const moves = { ArrowDown: index + 1, ArrowUp: index - 1, Home: 0, End: list.length - 1 };
  if (event.key in moves && list.length > 0 && !(document.activeElement instanceof HTMLInputElement && event.key in { Home: 1, End: 1 })) {
    event.preventDefault();
    list[(moves[event.key] + list.length) % list.length].focus();
  }
}

/** The default `onOpen`: nothing to fill. */
function ignoreOpen() {}

/**
 * Connect a button and its panel.
 * @param {Object} options - the parts.
 * @param {HTMLElement} options.wrapper - holds the button and the panel (the focus and clicks outside it close the panel).
 * @param {HTMLElement} options.button - opens and closes the panel.
 * @param {HTMLElement} options.panel - the floating panel (`hidden` while closed).
 * @param {Function} [options.onOpen] - called each time the panel opens, to fill it.
 * @param {Function} [options.onClose] - called each time the panel closes.
 * @param {Function} [options.canOpen] - asked before the panel opens; when it answers false the click only does what
 *   that function did (for example go to a page).
 * @returns {{open: Function, close: Function, isOpen: Function}} the controls.
 */
export function createPopover({ wrapper, button, panel, onOpen = ignoreOpen, onClose, canOpen = () => true }) {
  const pop = { wrapper, button, panel, onOpen, onClose, onOutside: null };
  pop.onOutside = (event) => closeOnOutside(pop, event);
  const open = () => openPanel(pop);
  const close = (refocus) => closePanel(pop, refocus);
  button.setAttribute("aria-expanded", "false");
  button.addEventListener("click", () => (panel.hidden ? canOpen() && open() : close(true)));
  wrapper.addEventListener("keydown", (event) => handlePopoverKey(pop, event));
  wrapper.addEventListener("focusout", (event) => closeOnFocusLeave(pop, event));
  return { open, close, isOpen: () => !panel.hidden };
}
