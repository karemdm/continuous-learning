/**
 * The tabs of the right panel of the Label workspace (docs/UX.md 4.1): `Classes` and `Info` today, and `Shapes` and
 * `Model` when there are shapes and a model to show. A tab is listed only when it has something to show. It is a
 * real tab list: the arrow keys, Home and End move between tabs, and the panel of the chosen tab is the only one
 * that is visible.
 * @module components/label-tabs
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

let counter = 0;

/**
 * Create the tabs.
 * @param {Object} options - how it works.
 * @param {Array<{id: string, label: string, panel: HTMLElement, count?: Function}>} options.tabs - the tabs: `label`
 *   is a text key; `count`, when given, gives the number shown after the name (mono, muted), or null for none.
 * @param {string} options.initial - the id of the tab to show first.
 * @param {Function} [options.onChange] - called with the id when the person chooses a tab.
 * @returns {Object} the tabs: `element` (tab list and panels), `show(id)`, `current()` and `refresh()`.
 */
export function createLabelTabs({ tabs, initial, onChange = () => {} }) {
  counter += 1;
  const uid = `label-tab-${counter}`;
  let current = tabs.some((tab) => tab.id === initial) ? initial : tabs[0].id;
  const list = el("div", { class: "tabs", role: "tablist" });
  const buttons = new Map();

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

  /**
   * Draw which tab is chosen.
   */
  function paint() {
    for (const tab of tabs) {
      const chosen = tab.id === current;
      const button = buttons.get(tab.id);
      button.setAttribute("aria-selected", String(chosen));
      button.tabIndex = chosen ? 0 : -1;
      const count = tab.count ? tab.count() : null;
      button.replaceChildren(t(tab.label), ...(count === null ? [] : [" ", el("span", { class: "tab-count", text: String(count) })]));
      tab.panel.hidden = !chosen;
    }
    list.setAttribute("aria-label", t("ui.label.panel"));
  }

  /**
   * Choose a tab.
   * @param {string} id - the tab id.
   * @param {boolean} [byPerson=false] - true when the person chose it (the focus follows, the page is told).
   */
  function show(id, byPerson = false) {
    if (!buttons.has(id)) {
      return;
    }
    current = id;
    paint();
    if (byPerson) {
      buttons.get(id).focus();
      onChange(id);
    }
  }

  list.addEventListener("keydown", (event) => {
    const ids = tabs.map((tab) => tab.id);
    const at = ids.indexOf(current);
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (step !== undefined) {
      event.preventDefault();
      show(ids[(at + step + ids.length) % ids.length], true);
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      show(event.key === "Home" ? ids[0] : ids[ids.length - 1], true);
    }
  });

  paint();
  return { element, show, current: () => current, refresh: paint };
}
