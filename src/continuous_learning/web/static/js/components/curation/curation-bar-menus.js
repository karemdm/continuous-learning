/**
 * The menus of the Curation action bar (Role, More and Exclude): each item has a one-line help under its name and,
 * when it would change nothing, stays visible but disabled with the reason ("None has a suggestion."); when it
 * changes only some of the images, it says how many ("3 of 10 change").
 * @module components/curation/curation-bar-menus
 */

import { el } from "../../shell/dom.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { createPopover } from "../popover.js";

/**
 * Say what an item that changes `changes` of `count` images shows under its help.
 * @param {number} changes - how many images it changes.
 * @param {number} count - how many images it acts on.
 * @param {string} noneKey - the text key of the reason when it changes none.
 * @returns {{disabled: boolean, key: string, params: Object}|null} the note (disabled with its reason, or how many
 *   change), or null when it changes them all.
 */
export function changeNote(changes, count, noneKey) {
  if (changes === 0) {
    return { disabled: true, key: noneKey, params: {} };
  }
  if (changes < count) {
    return { disabled: false, key: "ui.curation.bar.some_change", params: { count: changes, total: count } };
  }
  return null;
}

/**
 * Give the notes of the items that depend on what the images hold.
 * @param {{count: number, taught: number, measure: number, suggested?: number}} summary - what the images hold.
 * @returns {{teach: Object|null, measure: Object|null, review: Object|null}} the note of Use as examples, Keep to
 *   measure and Send to review (see `changeNote`).
 */
export function selectionNotes(summary) {
  const { count, taught, measure } = summary;
  return {
    teach: changeNote(measure, count, "ui.curation.bar.none_measure"),
    measure: changeNote(taught, count, measure === count ? "ui.curation.bar.all_measure" : "ui.curation.bar.none_labeled"),
    review: changeNote(summary.suggested ?? 0, count, "ui.curation.bar.none_suggested"),
  };
}

/**
 * Build one item of a bar menu: its name, its help and, with a note, the reason it is disabled or how many change.
 * @param {Object} item - the item.
 * @param {string} item.icon - its icon.
 * @param {string} item.text - its name.
 * @param {string} [item.help] - what it does, in one line (none in a menu whose help sits on top).
 * @param {Object|null} [item.note] - see `changeNote`.
 * @param {boolean} [item.danger] - drawn as a destructive item.
 * @param {Function} item.onSelect - what it does.
 * @param {Function} close - closes the menu.
 * @returns {HTMLElement} the item.
 */
export function barItem(item, close) {
  const note = item.note ?? null;
  const label = el(
    "span",
    { class: "cur-option-text" },
    el("span", { text: item.text }),
    item.help ? el("span", { class: "muted cur-option-help", text: item.help }) : null,
    note ? el("span", { class: "muted cur-option-reason", text: t(note.key, note.params) }) : null,
  );
  return el("button", { type: "button", class: `menu-item popover-item${item.danger ? " menu-item-danger" : ""}`, disabled: note?.disabled === true, onclick: () => pickItem(item, close) }, icon(item.icon), label);
}

/**
 * Close the menu, then run the item picked.
 * @param {{onSelect: Function}} item - the item.
 * @param {Function} close - closes the menu.
 */
function pickItem(item, close) {
  close();
  item.onSelect();
}

/**
 * Build a menu of the bar: a button with its text and a ▾, and a panel filled each time it opens.
 * @param {Object} options - the menu.
 * @param {string} options.text - the text of the button.
 * @param {string} options.label - the accessible name of the panel.
 * @param {string} [options.kind] - the look of the button: `secondary` (default) or `danger`.
 * @param {string} [options.title] - the tooltip of the button.
 * @param {string} [options.name] - a class that names the menu in the bar (the phone keeps some of them only).
 * @param {Function} options.fill - called with the panel and `close()` each time it opens; it fills the panel
 *   (and may fill it again once it has read what the images hold).
 * @returns {HTMLElement} the menu (button and panel).
 */
export function barMenu({ text, label, kind = "secondary", title = null, name = "", fill }) {
  const button = el("button", { type: "button", class: `btn btn-${kind} cur-bar-menu`, title, "aria-haspopup": "true" }, el("span", { text }), icon("down"));
  return menuOf(button, label, name, fill);
}

/**
 * Build the ⋯ menu of the phone, More actions: an icon button whose panel holds the actions the phone bar leaves out.
 * @param {string} label - its name (the tooltip and the accessible name of the button and the panel).
 * @param {Function} fill - called with the panel and `close()` each time it opens.
 * @returns {HTMLElement} the menu (button and panel).
 */
export function sheetMenu(label, fill) {
  const button = el("button", { type: "button", class: "btn btn-icon btn-secondary cur-bar-menu", title: label, "aria-label": label, "aria-haspopup": "true" }, icon("more"));
  return menuOf(button, label, "cur-bar-sheet", fill);
}

/**
 * Put a menu button and its panel together, the panel filled each time it opens.
 * @param {HTMLElement} button - the button.
 * @param {string} label - the accessible name of the panel.
 * @param {string} name - a class that names the menu in the bar.
 * @param {Function} fill - called with the panel and `close()` each time it opens.
 * @returns {HTMLElement} the menu (button and panel).
 */
function menuOf(button, label, name, fill) {
  const panel = el("div", { class: "popover-panel cur-options cur-bar-panel", role: "group", "aria-label": label, hidden: true });
  const wrapper = el("div", { class: `popover cur-bar-popover${name ? ` ${name}` : ""}` }, button, panel);
  const popover = createPopover({ wrapper, button, panel, onOpen: () => fill(panel, () => popover.close(false)) });
  return wrapper;
}
