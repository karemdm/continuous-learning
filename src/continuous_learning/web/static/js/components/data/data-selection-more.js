/**
 * The "More" menu of the selection bar: the less used actions (Export, Tags, Move to task, Flag) share one menu, so
 * the bar keeps the main actions on one row and never covers the grid. A button is added to the menu by the module of
 * its action; the menu opens upward (the bar sits at the bottom), closes on Esc, on a click outside and on a choice.
 * @module components/data/data-selection-more
 */

import { el } from "../../shell/dom.js";

/**
 * Close the list.
 * @param {Object} s - the state of the page.
 * @param {boolean} refocus - give the focus back to the button that opened it.
 */
function closeMore(s, refocus) {
  const toggle = s.q("#selection-more-toggle");
  s.q("#selection-more-list").hidden = true;
  toggle.setAttribute("aria-expanded", "false");
  if (refocus) {
    toggle.focus();
  }
}

/**
 * Give the buttons of the list, in order.
 * @param {Object} s - the state of the page.
 * @returns {HTMLElement[]} the items.
 */
function moreItems(s) {
  return [...s.q("#selection-more-list").querySelectorAll(".menu-item")];
}

/**
 * Move between the items with the keys, close with Esc or Tab.
 * @param {Object} s - the state of the page.
 * @param {KeyboardEvent} event - the key pressed inside the menu.
 */
function handleKey(s, event) {
  const items = moreItems(s);
  const index = items.indexOf(document.activeElement);
  const moves = { ArrowDown: (index + 1) % items.length, ArrowUp: (index - 1 + items.length) % items.length, Home: 0, End: items.length - 1 };
  if (s.q("#selection-more-list").hidden) {
    return;
  }
  if (event.key === "Escape") {
    event.preventDefault();
    event.stopPropagation();
    closeMore(s, true);
  } else if (event.key in moves) {
    event.preventDefault();
    items[moves[event.key]].focus();
  } else if (event.key === "Tab") {
    closeMore(s, false);
  }
}

/**
 * Wire the menu: the toggle, the keys, a click outside and a choice.
 * @param {Object} s - the state of the page.
 */
export function wireSelectionMore(s) {
  const wrapper = s.q("#selection-more");
  const toggle = s.q("#selection-more-toggle");
  const list = s.q("#selection-more-list");
  toggle.addEventListener("click", () => {
    if (!list.hidden) {
      closeMore(s, true);
      return;
    }
    list.hidden = false;
    toggle.setAttribute("aria-expanded", "true");
    moreItems(s)[0].focus({ preventScroll: true });
  });
  wrapper.addEventListener("keydown", (event) => handleKey(s, event));
  list.addEventListener("click", () => closeMore(s, false));
  document.addEventListener("pointerdown", (event) => !wrapper.contains(event.target) && closeMore(s, false), { signal: s.signal });
}

/**
 * Put the button of an action in the menu, before the end of the list.
 * @param {Object} s - the state of the page.
 * @param {HTMLElement} button - the button (its handler and its text stay the business of its module).
 */
export function addToMore(s, button) {
  button.classList.remove("btn", "btn-secondary", "btn-sm");
  button.classList.add("menu-item");
  button.setAttribute("role", "menuitem");
  s.q("#selection-more-list").append(el("li", { role: "none" }, button));
}
