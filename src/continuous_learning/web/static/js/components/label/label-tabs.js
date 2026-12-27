/**
 * The tabs of the right panel of the Label workspace (docs/UX.md 4.1): `Classes` and `Info` today, and `Shapes` and
 * `Model` when there are shapes and a model to show. A tab is listed only when it has something to show. It is a
 * real tab list: the arrow keys, Home and End move between tabs, and the panel of the chosen tab is the only one
 * that is visible.
 * @module components/label/label-tabs
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";

let counter = 0;

/** The default `onChange`: nothing follows the choice. */
function ignoreChange() {}

/**
 * Draw which tab is chosen.
 * @param {{tabs: Array<Object>, buttons: Map<string, HTMLElement>, list: HTMLElement, current: string}} bar - the tabs,
 *   their buttons, the tab list and the id of the tab chosen.
 */
function paintTabs({ tabs, buttons, list, current }) {
  for (const tab of tabs) {
    const chosen = tab.id === current;
    const button = buttons.get(tab.id);
    button.setAttribute("aria-selected", String(chosen));
    button.tabIndex = chosen ? 0 : -1;
    const count = tab.count ? tab.count() : null;
    button.replaceChildren(typeof tab.label === "function" ? tab.label() : t(tab.label), ...(count ? [el("span", { class: "count", text: formatNumber(count) })] : []));
    tab.panel.hidden = !chosen;
  }
  list.setAttribute("aria-label", t("ui.label.panel"));
}

/**
 * Choose a tab.
 * @param {Object} bar - the state of the tabs (see `paintTabs`) and the `onChange` to call.
 * @param {string} id - the tab id.
 * @param {boolean} [byPerson=false] - true when the person chose it (the focus follows, the page is told).
 */
function showTab(bar, id, byPerson = false) {
  if (!bar.buttons.has(id)) {
    return;
  }
  bar.current = id;
  paintTabs(bar);
  bar.buttons.get(id).scrollIntoView?.({ block: "nearest", inline: "nearest" });  // the row scrolls without a bar: never leave the chosen tab cut off
  if (byPerson) {
    bar.buttons.get(id).focus();
    bar.onChange(id);
  }
}

/**
 * Create the tabs.
 * @param {Object} options - how it works.
 * @param {Array<{id: string, label: string|Function, panel: HTMLElement, count?: Function}>} options.tabs - the tabs:
 *   `label` is a text key, or a function that gives the name (in the words of the type); `count`, when given, gives
 *   the number shown after the name in a count badge (none for 0 or null).
 * @param {string} options.initial - the id of the tab to show first.
 * @param {Function} [options.onChange] - called with the id when the person chooses a tab.
 * @returns {Object} the tabs: `element` (tab list and panels), `show(id)`, `current()` and `refresh()`.
 */
export function createLabelTabs({ tabs, initial, onChange = ignoreChange }) {
  counter += 1;
  const uid = `label-tab-${counter}`;
  const list = el("div", { class: "tabs", role: "tablist" });
  const buttons = new Map();
  const bar = { tabs, buttons, list, onChange, current: tabs.some((tab) => tab.id === initial) ? initial : tabs[0].id };
  const show = (id, byPerson = false) => showTab(bar, id, byPerson);

  for (const tab of tabs) {
    const button = el("button", {
      type: "button",
      class: "tab",
      role: "tab",
      id: `${uid}-${tab.id}`,
      "aria-controls": `${uid}-${tab.id}-panel`,
      onclick: () => show(tab.id, true),
    });
    buttons.set(tab.id, button);
    list.append(button);
    tab.panel.id = `${uid}-${tab.id}-panel`;
    tab.panel.setAttribute("role", "tabpanel");
    tab.panel.setAttribute("aria-labelledby", button.id);
    tab.panel.classList.add("tab-panel");
  }

  const element = el("div", { class: "label-tabs" }, list, ...tabs.map((tab) => tab.panel));

  list.addEventListener("keydown", (event) => {
    const ids = tabs.map((tab) => tab.id);
    const at = ids.indexOf(bar.current);
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (step !== undefined) {
      event.preventDefault();
      show(ids[(at + step + ids.length) % ids.length], true);
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      show(event.key === "Home" ? ids[0] : ids[ids.length - 1], true);
    }
  });

  paintTabs(bar);
  return { element, show, current: () => bar.current, refresh: () => paintTabs(bar) };
}
