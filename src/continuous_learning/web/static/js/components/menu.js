/**
 * Actions menu: a "more" button that opens a list of actions (open, rename, delete...).
 * The button has `aria-haspopup` and `aria-expanded`; Up and Down move between the items, Home and End jump,
 * Esc closes and gives the focus back to the button, and a click anywhere else closes it.
 * @module components/menu
 */

import { el } from "../shell/dom.js";
import { icon } from "../shell/icons.js";

const GAP_PX = 4;

/**
 * Place the list of a menu that sits in a scrolling frame on top of the page, next to its button: below it, or above
 * when there is no room below, so a frame that clips its content (a table) never cuts the menu.
 * @param {HTMLElement} list - the list of the menu (shown).
 * @param {HTMLElement} button - the button that opened it.
 */
function placeOnTop(list, button) {
  const box = button.getBoundingClientRect();
  const below = window.innerHeight - box.bottom - GAP_PX;
  const showBelow = list.offsetHeight <= below || box.top < below;
  list.style.position = "fixed";
  list.style.insetInlineEnd = `${Math.max(0, window.innerWidth - box.right)}px`;
  list.style.insetInlineStart = "auto";
  list.style.insetBlockStart = showBelow ? `${box.bottom + GAP_PX}px` : "auto";
  list.style.insetBlockEnd = showBelow ? "auto" : `${window.innerHeight - box.top + GAP_PX}px`;
}

/**
 * Give the list back its place in the menu (the style of the stylesheet).
 * @param {HTMLElement} list - the list of the menu.
 */
function placeInMenu(list) {
  for (const name of ["position", "insetInlineEnd", "insetInlineStart", "insetBlockStart", "insetBlockEnd"]) {
    list.style[name] = "";
  }
}

/**
 * Close the list.
 * @param {Object} menu - the parts of the menu: `button`, `list`, `onOutside` and `onMove`.
 * @param {boolean} refocus - give the focus back to the button.
 */
function closeMenu(menu, refocus) {
  menu.list.hidden = true;
  menu.button.setAttribute("aria-expanded", "false");
  document.removeEventListener("pointerdown", menu.onOutside);
  document.removeEventListener("scroll", menu.onMove, true);
  window.removeEventListener("resize", menu.onMove);
  placeInMenu(menu.list);
  if (refocus) {
    menu.button.focus();
  }
}

/**
 * Close the list when a click lands outside the menu.
 * @param {Object} menu - the parts of the menu (see `closeMenu`), with `wrapper`.
 * @param {Event} event - the pointer event.
 */
function closeOnOutside(menu, event) {
  if (!menu.wrapper.contains(event.target)) {
    closeMenu(menu, false);
  }
}

/**
 * Open the list and focus its first item.
 * @param {Object} menu - the parts of the menu (see `closeMenu`), with `wrapper` and `buttons`.
 */
function openMenu(menu) {
  menu.list.hidden = false;
  menu.button.setAttribute("aria-expanded", "true");
  document.addEventListener("pointerdown", menu.onOutside);
  if (menu.wrapper.closest(".table-frame, .table-scroll") !== null) {
    // a scrolling frame would clip the list: it floats over the page and closes when the page moves
    placeOnTop(menu.list, menu.button);
    document.addEventListener("scroll", menu.onMove, true);
    window.addEventListener("resize", menu.onMove);
  }
  menu.buttons[0].focus({ preventScroll: true });
}

/**
 * Close the list and run the action of an item.
 * @param {Object} menu - the parts of the menu (see `closeMenu`).
 * @param {{onSelect: Function}} item - the action chosen.
 */
function selectItem(menu, item) {
  closeMenu(menu, false);
  item.onSelect();
}

/**
 * Build the button of an item.
 * @param {Object} menu - the parts of the menu (see `closeMenu`).
 * @param {{label: string, icon: string, onSelect: Function, danger?: boolean}} item - the action.
 * @returns {HTMLElement} the button.
 */
function menuItem(menu, item) {
  return el(
    "button",
    {
      type: "button",
      role: "menuitem",
      class: item.danger ? "menu-item menu-item-danger" : "menu-item",
      onclick: () => selectItem(menu, item),
    },
    icon(item.icon),
    el("span", { text: item.label }),
  );
}

/**
 * Move between the items with the keys, close with Esc or Tab.
 * @param {Object} menu - the parts of the menu (see `closeMenu`), with `list` and `buttons`.
 * @param {KeyboardEvent} event - the key pressed inside the menu.
 */
function handleMenuKey(menu, event) {
  if (menu.list.hidden) {
    return;
  }
  const { buttons } = menu;
  const index = buttons.indexOf(document.activeElement);
  const moves = {
    ArrowDown: (index + 1) % buttons.length,
    ArrowUp: (index - 1 + buttons.length) % buttons.length,
    Home: 0,
    End: buttons.length - 1,
  };
  if (event.key === "Escape") {
    event.preventDefault();
    event.stopPropagation();
    closeMenu(menu, true);
  } else if (event.key in moves) {
    event.preventDefault();
    buttons[moves[event.key]].focus();
  } else if (event.key === "Tab") {
    closeMenu(menu, false);
  }
}

/**
 * Build an actions menu.
 * @param {Object} options - the menu.
 * @param {string} options.label - the (translated) accessible name of the button, for example "Actions for X".
 * @param {Array<{label: string, icon: string, onSelect: Function, danger?: boolean}>} options.items - the
 *   actions; `icon` is a name of `shell/icons.js`.
 * @param {string} [options.text] - the visible text of the button; without it the button is a "more" icon.
 * @param {string} [options.iconName] - the icon in front of `text` (default "more").
 * @param {string} [options.variant] - the look of a button with `text`: "secondary" (default) or "primary".
 * @param {string} [options.size] - the size of a button with `text`: "lg" (default), "md" (32 px) or "sm".
 * @returns {HTMLElement} the wrapper to place in the page (button and list).
 */
export function createMenu({ label, items, text, iconName = "more", variant = "secondary", size = "lg" }) {
  const button = el(
    "button",
    {
      type: "button",
      class: text ? `btn btn-${variant}${size === "md" ? "" : ` btn-${size}`}` : "btn btn-icon btn-secondary",
      "aria-label": text ? null : label,
      title: text ? null : label,
      "aria-haspopup": "menu",
      "aria-expanded": "false",
    },
    icon(iconName),
    text ? el("span", { text }) : null,
  );
  const list = el("ul", { class: "menu-list", role: "menu", "aria-label": label, hidden: true });
  const wrapper = el("div", { class: "menu" }, button, list);

  const menu = { wrapper, button, list, buttons: [], onOutside: null, onMove: null };
  menu.onOutside = (event) => closeOnOutside(menu, event);
  menu.onMove = () => closeMenu(menu, false);
  menu.buttons = items.map((item) => menuItem(menu, item));
  for (const entry of menu.buttons) {
    list.append(el("li", { role: "none" }, entry));
  }
  button.addEventListener("click", () => (list.hidden ? openMenu(menu) : closeMenu(menu, true)));
  wrapper.addEventListener("keydown", (event) => handleMenuKey(menu, event));
  return wrapper;
}
