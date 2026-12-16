/**
 * The one search field of Data > Images: a menu at its start chooses what the box searches, the file name (the list
 * narrows while the person types) or the content of the images with one of the backbones (Enter ranks them, best
 * first). Only the box of the choice is shown; changing the choice clears the search of the other one, so one
 * search narrows the list at a time.
 * @module components/data/data-search
 */

import { el } from "../../shell/dom.js";
import { currentLanguage, t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { backboneName } from "../text-search-state.js";

/** The value of the menu for the file name search. */
const NAME = "name";

/** The key of the browser setting that keeps what the box searches, per project. */
const MODE_KEY = "data_search_mode";

/**
 * Create the field around the file name search and the search by content.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {Object} options.imageSearch - the file name search (`components/image-search`).
 * @param {Object} options.textSearch - the search by content (`components/text-search`), made with `onOptions`.
 * @returns {Object} the field: `element`, `onOptions(options, chosen)` (to give to the search by content),
 *   `showName()` (search by file name again: a saved view put a name in the box) and `refresh()` (texts again).
 */
export function createDataSearch({ projectId, imageSearch, textSearch }) {
  const ds = { projectId, imageSearch, textSearch, options: [], chosen: null };
  ds.mode = readSetting(`${MODE_KEY}.${projectId}`, NAME) === NAME ? NAME : "content";
  ds.menu = el("select", { class: "input data-search-mode", id: "data-search-mode" });
  ds.menu.addEventListener("change", () => onMenu(ds));
  ds.element = el("div", { class: "data-search", role: "search" }, ds.menu, imageSearch.element, textSearch.element);
  paint(ds);
  return {
    element: ds.element,
    onOptions: (options, chosen) => takeOptions(ds, options, chosen),
    showName: () => showName(ds),
    refresh: () => paint(ds),
  };
}

/**
 * Take the backbones the search by content read, and the one chosen.
 * @param {Object} ds - the state of the field.
 * @param {Array<Object>} options - the backbones.
 * @param {string|null} chosen - the component chosen.
 */
function takeOptions(ds, options, chosen) {
  ds.options = options;
  ds.chosen = chosen;
  paint(ds);
}

/**
 * Show the file name box (a saved view put a name in it).
 * @param {Object} ds - the state of the field.
 */
function showName(ds) {
  ds.mode = NAME;
  paint(ds);
}

/**
 * Take a choice of the menu: clear the search of the other kind, keep the choice and give the backbone to the search.
 * @param {Object} ds - the state of the field.
 */
function onMenu(ds) {
  const value = ds.menu.value;
  const mode = value === NAME ? NAME : "content";
  if (mode !== ds.mode) {
    if (mode === NAME) {
      ds.textSearch.clear();
    } else {
      ds.imageSearch.clear();
    }
    ds.mode = mode;
    writeSetting(`${MODE_KEY}.${ds.projectId}`, mode);
  }
  if (mode !== NAME && value !== ds.chosen) {
    ds.chosen = value;
    ds.textSearch.pick(value);
  }
  paint(ds);
  const box = (mode === NAME ? ds.imageSearch : ds.textSearch).element;
  box.querySelector("input")?.focus();
}

/**
 * Draw the menu (the file name, then one entry per backbone) and show the box of the choice.
 * @param {Object} ds - the state of the field.
 */
function paint(ds) {
  const lang = currentLanguage();
  const name = el("option", { value: NAME, text: t("ui.data.search_mode.name") });
  const content = ds.options.map((option) => el("option", { value: option.component, text: t("ui.data.search_mode.content", { name: backboneName(option, lang) }) }));
  ds.menu.replaceChildren(name, ...content);
  const mode = content.length === 0 ? NAME : ds.mode;  // with no backbone to offer, the box searches the file name
  ds.menu.value = mode === NAME ? NAME : (ds.chosen ?? ds.options[0].component);
  ds.menu.setAttribute("aria-label", t("ui.data.search_mode.label"));
  ds.menu.title = t("ui.data.search_mode.label");
  ds.imageSearch.element.hidden = mode !== NAME;
  ds.textSearch.element.hidden = mode === NAME;
}
