/**
 * The left side of the picker, as in a system file dialog: the quick places the server finds (home, Desktop,
 * Documents, Downloads, Pictures, `/data`), the drives and mounted volumes, and the folders chosen last for this
 * kind of pick (images to import, a folder to export into, a CSV file...), kept in this browser.
 * @module components/picker/picker-places
 */

import { api } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";

/** How many recent folders are kept for each kind of pick. */
export const RECENT_COUNT = 5;
/** The places named in words; the others (drives, volumes, /data) show the end of their path. */
const NAMED = { home: "ui.browse.place.home", desktop: "ui.browse.place.desktop", documents: "ui.browse.place.documents", downloads: "ui.browse.place.downloads", pictures: "ui.browse.place.pictures" };
/** The places listed under Drives. */
const DRIVES = new Set(["drive", "volume"]);

let asked = null;

/**
 * Ask the server for the quick places once per page; a failure gives none and is asked again next time.
 * @returns {Promise<Array<{key: string, name: string, path: string}>>} the places.
 */
export function quickPlaces() {
  asked ??= api("/api/browse/places", { quiet: true })
    .then((data) => data.places ?? [])
    .catch(() => {
      asked = null;
      return [];
    });
  return asked;
}

/**
 * Name the kind of pick whose recent folders are kept together.
 * @param {Object} s - the state of the picker: its `mode` and whether it makes folders (`create`, an export).
 * @returns {string} the key of the setting.
 */
export function recentKey(s) {
  if (s.mode !== "folder") {
    return `picker_recent:${s.mode}`;
  }
  return `picker_recent:${s.create ? "export" : "import"}`;
}

/**
 * Read the recent folders of this kind of pick.
 * @param {Object} s - the state of the picker.
 * @returns {string[]} the folders, the last chosen first.
 */
export function readRecent(s) {
  try {
    const kept = JSON.parse(readSetting(recentKey(s), "[]"));
    return Array.isArray(kept) ? kept.filter((item) => typeof item === "string").slice(0, RECENT_COUNT) : [];
  } catch (error) {
    return [];
  }
}

/**
 * Put a folder first in the recent folders of this kind of pick.
 * @param {Object} s - the state of the picker.
 * @param {string} folder - the folder chosen, or the one that holds the file chosen.
 */
export function keepRecent(s, folder) {
  const kept = [folder, ...readRecent(s).filter((item) => item !== folder)].slice(0, RECENT_COUNT);
  writeSetting(recentKey(s), JSON.stringify(kept));
}

/**
 * Give the folder that holds a file.
 * @param {string} path - the path of the file.
 * @returns {string} the folder (with its last separator for a root).
 */
export function folderOf(path) {
  const cut = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
  if (cut < 0) {
    return "";
  }
  const root = cut === 0 || (cut === 2 && path[1] === ":");
  return path.slice(0, root ? cut + 1 : cut);
}

/**
 * Show the places, the drives and the recent folders on the left side.
 * @param {Object} s - the state of the picker; `s.go(path)` opens a folder.
 * @param {Array<{key: string, name: string, path: string}>} places - the quick places.
 */
export function showPlaces(s, places) {
  const recent = readRecent(s).map((path) => ({ key: "recent", name: path.split(/[\\/]/).filter(Boolean).pop() || path, path }));
  const sections = [
    ["ui.browse.places", places.filter((place) => !DRIVES.has(place.key))],
    ["ui.browse.drives", places.filter((place) => DRIVES.has(place.key))],
    ["ui.browse.recent", recent],
  ];
  s.places.replaceChildren(...sections.filter(([, items]) => items.length).map(([key, items]) => section(s, key, items)));
  markPlace(s);
}

/**
 * Build one section of the left side.
 * @param {Object} s - the state of the picker.
 * @param {string} key - the i18n key of its heading.
 * @param {Array<{key: string, name: string, path: string}>} items - its places.
 * @returns {HTMLElement} the section.
 */
function section(s, key, items) {
  const heading = el("h3", { class: "path-places-title", text: t(key) });
  const list = el("ul", { class: "path-places-list" }, ...items.map((item) => el("li", {}, placeButton(s, item))));
  return el("div", { class: "path-places-section" }, heading, list);
}

/**
 * Make the button of one place.
 * @param {Object} s - the state of the picker.
 * @param {{key: string, name: string, path: string}} place - the place.
 * @returns {HTMLButtonElement} the button.
 */
function placeButton(s, place) {
  const name = place.key in NAMED ? t(NAMED[place.key]) : place.name;
  return el("button", { type: "button", class: "path-place", title: place.path, "data-path": place.path, onclick: () => s.go(place.path) }, icon("folder"), el("span", { text: name }));
}

/**
 * Mark the place that is the folder shown.
 * @param {Object} s - the state of the picker.
 */
export function markPlace(s) {
  const shown = s.data?.path ?? null;
  for (const button of s.places.querySelectorAll(".path-place")) {
    if (button.dataset.path === shown) {
      button.setAttribute("aria-current", "location");
    } else {
      button.removeAttribute("aria-current");
    }
  }
}
