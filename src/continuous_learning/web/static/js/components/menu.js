/**
 * Actions menu: a "more" button that opens a list of actions (open, rename, delete...).
 * The button has `aria-haspopup` and `aria-expanded`; Up and Down move between the items, Home and End jump,
 * Esc closes and gives the focus back to the button, and a click anywhere else closes it.
 * @module components/menu
 */

import { el } from "../shell/dom.js";
import { icon } from "../shell/icons.js";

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

  const onOutside = (event) => {
    if (!wrapper.contains(event.target)) {
      close(false);
    }
  };

  /**
   * Close the list.
   * @param {boolean} refocus - give the focus back to the button.
   */
  function close(refocus) {
    list.hidden = true;
    button.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", onOutside);
    if (refocus) {
      button.focus();
    }
  }

  const buttons = items.map((item) =>
    el(
      "button",
      {
        type: "button",
        role: "menuitem",
        class: item.danger ? "menu-item menu-item-danger" : "menu-item",
        onclick: () => {
          close(false);
          item.onSelect();
        },
      },
      icon(item.icon),
      el("span", { text: item.label }),
    ),
  );
  for (const entry of buttons) {
    list.append(el("li", { role: "none" }, entry));
  }

  /** Open the list and focus its first item. */
  function open() {
    list.hidden = false;
    button.setAttribute("aria-expanded", "true");
    document.addEventListener("pointerdown", onOutside);
    buttons[0].focus();
  }

  button.addEventListener("click", () => (list.hidden ? open() : close(true)));
  wrapper.addEventListener("keydown", (event) => {
    if (list.hidden) {
      return;
    }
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
      close(true);
    } else if (event.key in moves) {
      event.preventDefault();
      buttons[moves[event.key]].focus();
    } else if (event.key === "Tab") {
      close(false);
    }
  });
  return wrapper;
}
