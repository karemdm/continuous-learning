/**
 * A popover: a button that opens a floating panel next to it (the project switcher, the activity list, the
 * overflow menu of the top bar, the "More" sheet of the phone).
 *
 * The button has `aria-expanded`; Esc closes the panel and gives the focus back to the button, a click or the focus
 * leaving the wrapper closes it, and Up and Down move between the items (elements with the class `popover-item`).
 * @module components/popover
 */

/**
 * Connect a button and its panel.
 * @param {Object} options - the parts.
 * @param {HTMLElement} options.wrapper - holds the button and the panel (the focus and clicks outside it close the panel).
 * @param {HTMLElement} options.button - opens and closes the panel.
 * @param {HTMLElement} options.panel - the floating panel (`hidden` while closed).
 * @param {Function} [options.onOpen] - called each time the panel opens, to fill it.
 * @param {Function} [options.onClose] - called each time the panel closes.
 * @returns {{open: Function, close: Function, isOpen: Function}} the controls.
 */
export function createPopover({ wrapper, button, panel, onOpen = () => {}, onClose }) {
  const items = () => [...panel.querySelectorAll(".popover-item:not([disabled])")];

  const onOutside = (event) => {
    if (!wrapper.contains(event.target)) {
      close(false);
    }
  };

  /**
   * Close the panel.
   * @param {boolean} refocus - give the focus back to the button.
   */
  function close(refocus) {
    if (panel.hidden) {
      return;
    }
    panel.hidden = true;
    button.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", onOutside);
    onClose?.();
    if (refocus) {
      button.focus();
    }
  }

  /** Open the panel and focus its first item. */
  function open() {
    onOpen();
    panel.hidden = false;
    button.setAttribute("aria-expanded", "true");
    document.addEventListener("pointerdown", onOutside);
    items()[0]?.focus();
  }

  button.setAttribute("aria-expanded", "false");
  button.addEventListener("click", () => (panel.hidden ? open() : close(true)));
  wrapper.addEventListener("keydown", (event) => {
    if (panel.hidden) {
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      close(true);
      return;
    }
    const list = items();
    const index = list.indexOf(document.activeElement);
    const moves = { ArrowDown: index + 1, ArrowUp: index - 1, Home: 0, End: list.length - 1 };
    if (event.key in moves && list.length > 0 && !(document.activeElement instanceof HTMLInputElement && event.key in { Home: 1, End: 1 })) {
      event.preventDefault();
      list[(moves[event.key] + list.length) % list.length].focus();
    }
  });
  wrapper.addEventListener("focusout", (event) => {
    if (event.relatedTarget && !wrapper.contains(event.relatedTarget)) {
      close(false);
    }
  });
  return { open, close, isOpen: () => !panel.hidden };
}
