/**
 * The sections of the application Settings page (General, Shortcuts, Templates, Components, Storage, Trash): a side
 * list of tabs, a row of tabs on a phone, that shows one short page at a time. The section chosen is kept in the browser, so
 * the page opens where the person left it; the arrow keys, Home and End move between the tabs. A panel opened from its
 * tab gets a `cl:shown` event, so it reads its numbers again (an action in another section may have changed them).
 * @module components/settings-sections
 */

import { parseHash } from "../shell/routes.js";
import { readSetting, writeSetting } from "../shell/store.js";

/** The key of the browser setting that keeps the section shown. */
const SECTION_KEY = "settings_section";

/** The event a panel gets when the person opens it from its tab. */
export const SHOWN_EVENT = "cl:shown";

/** The event `document` gets when a tab changes the address: the shell draws the breadcrumb and the title again. */
export const TAB_EVENT = "cl:settings-tab";

/** The keys that move between the tabs, and how far. */
const MOVES = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 };

/**
 * Show one section: select its tab and show its panel, the others hidden.
 * @param {HTMLElement} page - the Settings page.
 * @param {string} name - the section.
 */
function showSection(page, name) {
  for (const tab of page.querySelectorAll("[data-settings-tab]")) {
    const chosen = tab.dataset.settingsTab === name;
    tab.setAttribute("aria-selected", String(chosen));
    tab.tabIndex = chosen ? 0 : -1;
    if (chosen) {
      tab.scrollIntoView?.({ block: "nearest", inline: "nearest" });  // the row of tabs of a phone scrolls to it
    }
  }
  for (const panel of page.querySelectorAll("[data-settings-panel]")) {
    panel.hidden = panel.dataset.settingsPanel !== name;
  }
}

/**
 * Take a key on the list of tabs: the arrows move to the next or the previous tab, Home and End to the first or last.
 * @param {HTMLElement} page - the Settings page.
 * @param {KeyboardEvent} event - the key.
 */
function walk(page, event) {
  const tabs = [...page.querySelectorAll("[data-settings-tab]")];
  const at = tabs.indexOf(document.activeElement);
  let next = null;
  if (event.key in MOVES && at >= 0) {
    next = tabs[(at + MOVES[event.key] + tabs.length) % tabs.length];
  } else if (event.key === "Home" || event.key === "End") {
    next = event.key === "Home" ? tabs[0] : tabs[tabs.length - 1];
  }
  if (next !== null) {
    event.preventDefault();
    open(page, next.dataset.settingsTab);
    next.focus();
  }
}

/**
 * Open a section from its tab: show it, then tell its panel it is in view again.
 * @param {HTMLElement} page - the Settings page.
 * @param {string} name - the section.
 */
function open(page, name) {
  const before = readSetting(SECTION_KEY, "");
  choose(page, name);
  if (before !== name) {
    page.querySelector(`[data-settings-panel="${name}"]`)?.dispatchEvent(new CustomEvent(SHOWN_EVENT));
  }
}

/**
 * Show a section and keep it for the next visit.
 * @param {HTMLElement} page - the Settings page.
 * @param {string} name - the section.
 */
function choose(page, name) {
  writeSetting(SECTION_KEY, name);
  showSection(page, name);
  window.history.replaceState(null, "", name === "general" ? "#/settings" : `#/settings/${name}`);  // reload and a shared link open this tab
  document.dispatchEvent(new CustomEvent(TAB_EVENT));
}

/**
 * Run a loader once, when the first of some sections is in view (now, when one already is).
 * @param {HTMLElement} page - the Settings page.
 * @param {string[]} names - the sections that need the loader.
 * @param {Function} load - reads the data and draws the cards; called at most once.
 */
export function loadWhenShown(page, names, load) {
  const panels = names.map((name) => page.querySelector(`[data-settings-panel="${name}"]`)).filter(Boolean);
  if (panels.some((panel) => !panel.hidden)) {
    load();
    return;
  }
  let loaded = false;
  for (const panel of panels) {
    panel.addEventListener(SHOWN_EVENT, () => {
      if (!loaded) {
        loaded = true;
        load();
      }
    });
  }
}

/**
 * Wire the tabs of the Settings page and open the section the address names (General when it names none).
 * @param {HTMLElement} page - the Settings page.
 */
export function showSettingsSections(page) {
  const tabs = [...page.querySelectorAll("[data-settings-tab]")];
  const names = tabs.map((tab) => tab.dataset.settingsTab);
  const asked = parseHash(window.location.hash).tab;  // `#/settings/storage`
  choose(page, names.includes(asked) ? asked : names[0]);  // `#/settings` is the address of General
  for (const tab of tabs) {
    tab.addEventListener("click", () => open(page, tab.dataset.settingsTab));
  }
  page.querySelector(".settings-nav").addEventListener("keydown", (event) => walk(page, event));
}
