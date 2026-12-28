/**
 * The class picker: one search box (sticky on top), the classes used last, and the full list, in a panel that
 * scrolls. It is the only way classes are chosen, on the Label screen and in the dialogs of the Data screen, so
 * 5 classes and 500 classes behave the same way.
 *
 * Up to 30 classes they are wrapped chips (a big target each, the first nine with their number key); above
 * that the panel switches to a compact list with one class per line, which stays readable and fast with
 * hundreds of them. Typing filters by name (accents and case ignored, best matches first); the arrow keys move
 * through the matches, Enter picks, Esc clears the text (with `onEscape`, the Label screen, it also leaves the
 * search in the same press, so the keys go back to the image). The list is a `listbox` driven from the search box
 * (`aria-activedescendant`), so a screen reader hears the match count and the highlighted class.
 *
 * With `onCreate` (the Label screen) a search with no result offers "Create the class ..." with the text typed,
 * and a second Enter (the first one only highlights it) does the same, so a class that is missing is added without leaving the screen.
 * @module components/class-picker
 */

import { errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { classSwatch } from "./class-chip.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { RECENT_MAX } from "../shell/recent-classes.js";
import { searchByName } from "../shell/search.js";

/** Above this many classes the list becomes the compact one-per-line view. */
export const COMPACT_ABOVE = 30;
/** With at most this many classes the "recent" row adds nothing (every class is already on screen). */
const RECENT_FROM = 9;
const KEYED = 9;

let counter = 0;

/**
 * Create a picker.
 * @param {Object} options - how it works.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes in project order.
 * @param {Object<string, number>} [options.counts] - images per class id, shown on each class.
 * @param {string[]} [options.recent] - class ids used last, newest first (shown when there are many classes).
 * @param {string|string[]|null} [options.currentId] - the class that is "current" (marked with a check); a list marks
 *   every class of an image in a project with several classes per image (the list is then multi-select).
 * @param {boolean} [options.numbered=true] - show the number key (1 to 9) on the first nine classes.
 * @param {Function} options.onPick - called with the class that was chosen and how (`click` or `key`).
 * @param {Function} [options.onEscape] - called when Esc leaves the search: Esc then clears the text and leaves in one
 *   press (without it, a first Esc only clears the text, so a dialog stays open).
 * @param {Function} [options.onCreate] - makes a class from the text typed, `(name) => Promise`; it rejects
 *   with the refusal (shown under the button). Without it the picker only chooses.
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js` says shapes, not boxes, in a
 *   segmentation type); it words the hint of the count of a class.
 * @param {string} [options.hint] - the key of that hint: about images with a class (the default), or about boxes
 *   (`ui.picker.count_hint`, which the boxes screen passes).
 * @param {string} [options.createHint] - the key of the hint under "Create the class": the class goes to
 *   this image (the default), or to the selected box or the next one (`ui.boxes.picker.create_hint`,
 *   worded by `words`).
 * @param {Function} [options.describe] - gives the accessible name of a class, `(class, count, place) => string`
 *   (`place` is its position in the project order, 0 for the first).
 * @param {Function} [options.onAbsent] - called with a class whose "not here on this image" button was pressed; with
 *   it, each row has that button (the image editors), and `setAbsent` shows which classes are marked.
 * @returns {Object} the picker: `element`, `focusSearch(seed)`, `clearSearch()`, `hasQuery()`, `setClasses`,
 *   `setCounts`, `setRecent`, `setCurrent`, `setAbsent(absent, boxed)`, `refresh()` (texts again) and `visibleIds()`.
 */
export function createClassPicker({
  classes,
  counts = {},
  recent = [],
  currentId = null,
  numbered = true,
  onPick,
  onEscape,
  onCreate,
  words = t,
  hint = "ui.picker.count_hint_image",
  createHint = "ui.picker.create_hint",
  describe = (item, count) => `${item.name}, ${t("ui.picker.images", { count })}`,
  onAbsent = null,
}) {
  counter += 1;
  const options = { classes, counts, recent, currentId, numbered, onPick, onEscape, onCreate, words, hint };
  Object.assign(options, { createHint, describe, onAbsent, absent: [], boxed: [] });
  const s = createState(`picker-${counter}`, options);
  s.input.addEventListener("input", () => onInput(s));
  s.input.addEventListener("keydown", (event) => onKey(s, event));
  s.list.addEventListener("click", (event) => onListClick(s, event));
  // a mouse press on a row must not take the focus away from the search box mid-typing
  s.list.addEventListener("mousedown", (event) => event.preventDefault());
  indexClasses(s);
  render(s);
  return {
    element: s.element,
    focusSearch: (seed = "") => focusSearch(s, seed),
    clearSearch: () => clearSearch(s),
    hasQuery: () => s.query !== "",
    setClasses: (next) => setClasses(s, next),
    setCounts: (next) => update(s, { counts: next }),
    setRecent: (next) => update(s, { recent: next }),
    setCurrent: (id) => update(s, { currentId: id }),
    setAbsent: (absent, boxed) => setAbsent(s, absent, boxed),
    refresh: () => render(s, false),
    visibleIds: () => s.shown.map((item) => item.id),
  };
}

/**
 * Make the state of the picker and its elements.
 * @param {string} uid - the prefix of the ids of the picker.
 * @param {Object} options - the options of `createClassPicker`.
 * @returns {Object} the state: `positions` gives the place of each class (its number key), `shown` the classes
 *   that match, `active` the highlighted class and `armed` true after a first Enter on "Create the class" (it only
 *   highlights it; the second one creates).
 */
function createState(uid, options) {
  const s = { uid, ...options, positions: new Map(), shown: [], active: null, query: "", creating: false, createError: "", armed: false };
  s.input = el("input", {
    type: "search",
    class: "input picker-input",
    role: "combobox",
    "aria-expanded": "true",
    "aria-controls": `${uid}-list`,
    "aria-autocomplete": "list",
    autocomplete: "off",
    autocapitalize: "off",
    spellcheck: "false",
    enterkeyhint: "go",
  });
  s.status = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  s.recentBox = el("div", { class: "picker-recent" });
  s.heading = el("p", { class: "picker-section" });
  s.list = el("ul", { class: "picker-list", role: "listbox", id: `${uid}-list` });
  s.empty = el("div", { class: "picker-empty", hidden: true });
  s.element = el(
    "div",
    { class: "picker" },
    el("div", { class: "picker-search" }, s.input, s.status),
    el("div", { class: "picker-scroll" }, s.recentBox, s.heading, s.list, s.empty),
  );
  return s;
}

/**
 * Choose a class: clear the text, take the focus off the box (so number keys work again) and tell the page.
 * @param {Object} s - the state of the picker.
 * @param {{id: string, name: string, color: string}} item - the class.
 * @param {"click"|"key"} how - with the pointer or with the keyboard (Enter in the search).
 */
function pick(s, item, how) {
  clearSearch(s);
  s.input.blur();
  s.onPick(item, how);
}

/**
 * Give the tooltip of a class: its name, and its description when Settings gave it one.
 * @param {{name: string, description?: string}} item - the class.
 * @returns {string} the text.
 */
export function classTitle(item) {
  return item.description ? `${item.name}: ${item.description}` : item.name;
}

/**
 * Build the row or chip of one class.
 * @param {Object} s - the state of the picker.
 * @param {{id: string, name: string, color: string}} item - the class.
 * @returns {HTMLElement} the list item.
 */
function buildOption(s, item) {
  const place = s.positions.get(item.id) ?? 0;
  const count = s.counts[item.id] ?? 0;
  const option = el(
    "li",
    {
      class: "picker-option",
      role: "option",
      id: `${s.uid}-${item.id}`,
      "data-id": item.id,
      "aria-selected": String(isCurrent(s, item.id)),
      "aria-label": s.describe(item, count, place),
      "aria-description": item.description || null,
      title: classTitle(item),
      style: `--c: ${item.color}`,
    },
    s.numbered ? el("span", { class: place < KEYED ? "picker-key" : "picker-key picker-key-slot", "aria-hidden": "true", text: place < KEYED ? String(place + 1) : "" }) : null,
    classSwatch(item),
    el("span", { class: "picker-name", text: item.name }),
    s.onAbsent ? absentButton(s, item) : null,
    s.absent.includes(item.id)
      ? el("span", { class: "picker-count", "aria-hidden": "true", text: t("ui.picker.not_here_count") })
      : el("span", { class: "picker-count", "aria-hidden": "true", title: s.words(s.hint), text: t("ui.picker.count_short", { count: formatNumber(count) }) }),
    isCurrent(s, item.id) ? el("span", { class: "picker-current", "aria-hidden": "true" }, icon("check")) : null,
  );
  if (item.id === s.active) {
    option.classList.add("is-active");
  }
  option.classList.toggle("is-absent", s.absent.includes(item.id));
  return option;
}

/**
 * Tell whether a class is the current one (or one of the current ones).
 * @param {Object} s - the state of the picker.
 * @param {string} id - the class id.
 * @returns {boolean} true when it is marked with a check.
 */
function isCurrent(s, id) {
  return Array.isArray(s.currentId) ? s.currentId.includes(id) : id === s.currentId;
}

/**
 * Build the "not here on this image" button of a class row: pressed while the class is marked; a class with boxes on
 * the image cannot be marked, and the button says why (a press still tells it, as N does).
 * @param {Object} s - the state of the picker.
 * @param {{id: string, name: string}} item - the class.
 * @returns {HTMLElement} the button.
 */
function absentButton(s, item) {
  const on = s.absent.includes(item.id);
  const boxed = !on && s.boxed.includes(item.id);
  const label = boxed ? s.words("ui.boxes.absent.has_boxes", { name: item.name }) : t("ui.picker.not_here", { name: item.name });
  return el(
    "button",
    {
      type: "button",
      class: "btn btn-ghost btn-icon picker-absent",
      "data-id": item.id,
      "aria-pressed": String(on),
      "aria-disabled": boxed ? "true" : null,
      "aria-label": label,
      title: label,
    },
    icon("eye_off"),
  );
}

/**
 * Show which classes are marked "not here" on the image on screen and which have boxes on it.
 * @param {Object} s - the state of the picker.
 * @param {string[]} absent - the classes marked not here.
 * @param {string[]} boxed - the classes with boxes on the image.
 */
function setAbsent(s, absent, boxed) {
  s.absent = absent;
  s.boxed = boxed;
  render(s, false);
}

/**
 * Build the button of one recent class.
 * @param {Object} s - the state of the picker.
 * @param {{id: string, name: string, color: string}} item - the class.
 * @param {number} index - its place in the row (the key is Shift and that number plus one).
 * @returns {HTMLElement} the list item.
 */
function recentItem(s, item, index) {
  return el(
    "li",
    {},
    el(
      "button",
      {
        type: "button",
        class: "picker-recent-item",
        style: `--c: ${item.color}`,
        title: classTitle(item),
        "aria-label": s.describe(item, s.counts[item.id] ?? 0, s.positions.get(item.id) ?? 0),
        "aria-description": item.description || null,
        onclick: () => pick(s, item, "click"),
      },
      el("span", { class: "picker-key picker-key-shift", "aria-hidden": "true", text: `⇧${index + 1}` }),
      classSwatch(item),
      el("span", { class: "picker-name", text: item.name }),
    ),
  );
}

/**
 * Draw the "recent" row (only with many classes, and not while searching).
 * @param {Object} s - the state of the picker.
 */
function renderRecent(s) {
  const byId = new Map(s.classes.map((item) => [item.id, item]));
  const items = s.recent.map((id) => byId.get(id)).filter(Boolean).slice(0, RECENT_MAX);
  const visible = s.classes.length > RECENT_FROM && items.length > 0 && s.query === "";
  s.recentBox.hidden = !visible;
  if (!visible) {
    s.recentBox.replaceChildren();
    return;
  }
  s.recentBox.replaceChildren(
    el("p", { class: "picker-section", text: t("ui.picker.recent") }),
    el("ul", { class: "picker-recent-list" }, ...items.map((item, index) => recentItem(s, item, index))),
  );
}

/**
 * Draw what shows when nothing matches: the sentence and "Create the class ..." (with `onCreate`); the ×
 * of the search box clears it.
 * @param {Object} s - the state of the picker.
 */
function renderEmpty(s) {
  const name = s.query.trim();
  const make = s.onCreate && name !== ""
    ? [
        el("button", { type: "button", class: `btn btn-primary picker-create${s.armed ? " is-armed" : ""}`, disabled: s.creating, onclick: () => create(s) }, icon("plus"), el("span", { text: t("ui.picker.create", { name }) })),
        el("p", {
          class: "muted picker-create-hint",
          text: s.armed ? t("ui.picker.create_armed", { name }) : s.words(s.createHint),
        }),
        s.createError ? el("p", { class: "field-error", role: "alert", text: s.createError }) : null,
      ].filter(Boolean)
    : [];
  s.empty.replaceChildren(el("p", { text: t("ui.picker.none", { query: s.query }) }), ...make);
}

/**
 * Draw the list for the text typed so far.
 * @param {Object} s - the state of the picker.
 * @param {boolean} [resetActive=true] - highlight the best match (false keeps the highlighted class).
 */
function render(s, resetActive = true) {
  const { classes, query, input } = s;
  s.element.dataset.compact = String(classes.length > COMPACT_ABOVE);
  s.shown = searchByName(classes, query);
  if (resetActive) {
    s.active = query === "" ? null : (s.shown[0]?.id ?? null);
  }
  renderRecent(s);
  const focused = document.activeElement;
  const held = focused && s.list.contains(focused) ? focused.closest(".picker-absent") : null;
  s.list.replaceChildren(...s.shown.map((item) => buildOption(s, item)));
  if (held) {  // the rows are drawn again: the focus stays on the same "not here" button
    s.list.querySelector(`.picker-absent[data-id="${CSS.escape(held.dataset.id)}"]`)?.focus({ preventScroll: true });
  }
  s.empty.hidden = s.shown.length > 0;
  s.list.hidden = s.shown.length === 0;
  // with no match the sentence of the empty state says it, so the heading does not repeat it
  const keysCut = s.numbered && classes.length > KEYED;  // the keys stop at the ninth class: say how to reach the others
  const quiet = query === "" && !(classes.length > COMPACT_ABOVE || keysCut || !s.recentBox.hidden);
  s.heading.hidden = s.shown.length === 0 || quiet;
  s.heading.textContent = query === "" ? t(keysCut ? "ui.picker.all_keys" : "ui.picker.all", { count: classes.length }) : t("ui.picker.results", { count: s.shown.length });
  input.setAttribute("placeholder", t("ui.picker.search"));
  input.setAttribute("aria-label", t("ui.picker.search_label", { count: classes.length }));
  s.list.setAttribute("aria-label", t("ui.picker.list"));
  s.list.setAttribute("aria-multiselectable", String(Array.isArray(s.currentId)));
  if (s.shown.length === 0) {
    renderEmpty(s);
  }
  s.status.textContent = s.armed ? t("ui.picker.create_armed", { name: query.trim() }) : query === "" ? "" : t("ui.picker.results", { count: s.shown.length });
  input.setAttribute("aria-activedescendant", s.active ? `${s.uid}-${s.active}` : "");
}

/**
 * Move the highlight to another class and keep it on screen.
 * @param {Object} s - the state of the picker.
 * @param {string|null} id - the class id.
 */
function setActive(s, id) {
  s.active = id;
  for (const option of s.list.children) {
    option.classList.toggle("is-active", option.dataset.id === id);
  }
  s.input.setAttribute("aria-activedescendant", id ? `${s.uid}-${id}` : "");
  document.getElementById(`${s.uid}-${id}`)?.scrollIntoView({ block: "nearest" });
}

/**
 * Make a class from the text typed and let the page use it (a refusal is shown under the button).
 * @param {Object} s - the state of the picker.
 * @returns {Promise<void>} resolves when the class was made or refused.
 */
async function create(s) {
  s.armed = false;
  const name = s.query.trim();
  if (!s.onCreate || name === "" || s.creating) {
    return;
  }
  s.creating = true;
  s.createError = "";
  render(s, false);
  try {
    await s.onCreate(name);
    s.creating = false;
    clearSearch(s);
    s.input.blur();
  } catch (error) {
    s.creating = false;
    s.createError = errorText(error);
    render(s, false);
  }
}

/**
 * Empty the search box and show every class again.
 * @param {Object} s - the state of the picker.
 */
function clearSearch(s) {
  s.query = "";
  s.armed = false;
  s.input.value = "";
  render(s);
}

/**
 * Search for the text typed.
 * @param {Object} s - the state of the picker.
 */
function onInput(s) {
  s.query = s.input.value;
  s.createError = "";
  s.armed = false;
  render(s);
}

/**
 * Move the highlight up or down the matches.
 * @param {Object} s - the state of the picker.
 * @param {number} step - 1 for down, -1 for up.
 */
function stepActive(s, step) {
  const { shown } = s;
  if (shown.length === 0) {
    return;
  }
  const at = shown.findIndex((item) => item.id === s.active);
  const next = at === -1 ? (step === 1 ? 0 : shown.length - 1) : Math.max(0, Math.min(shown.length - 1, at + step));
  setActive(s, shown[next].id);
}

/**
 * Choose the highlighted class with Enter; with no match, the first Enter highlights "Create the class" and the
 * second one creates it (a typo plus Enter must not make a class).
 * @param {Object} s - the state of the picker.
 */
function onEnter(s) {
  const chosen = s.shown.find((item) => item.id === s.active) ?? (s.query === "" ? null : s.shown[0]);
  if (chosen) {
    pick(s, chosen, "key");
  } else if (s.shown.length === 0 && s.onCreate && s.query.trim() !== "") {
    if (s.armed) {
      create(s);
    } else {
      s.armed = true;
      render(s, false);
      s.empty.querySelector(".picker-create")?.scrollIntoView({ block: "nearest" });
    }
  }
}

/**
 * Handle the keys of the search box: the arrows, Enter and Esc.
 * @param {Object} s - the state of the picker.
 * @param {KeyboardEvent} event - the key.
 */
function onKey(s, event) {
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    stepActive(s, event.key === "ArrowDown" ? 1 : -1);
  } else if (event.key === "Enter") {
    event.preventDefault();
    onEnter(s);
  } else if (event.key === "Escape") {
    const typed = s.query !== "";
    if (typed) {
      event.preventDefault();
      event.stopPropagation();
      clearSearch(s);
    }
    if (!typed || s.onEscape) {
      s.input.blur();
      s.onEscape?.();
    }
  }
}

/**
 * Choose the class of a clicked row.
 * @param {Object} s - the state of the picker.
 * @param {MouseEvent} event - the click.
 */
function onListClick(s, event) {
  const option = event.target.closest(".picker-option");
  const item = option && s.classes.find((candidate) => candidate.id === option.dataset.id);
  if (item && event.target.closest(".picker-absent")) {
    s.onAbsent(item);
  } else if (item) {
    pick(s, item, "click");
  }
}

/**
 * Set the positions of the classes (their number keys) from the order of the list.
 * @param {Object} s - the state of the picker.
 */
function indexClasses(s) {
  s.positions = new Map(s.classes.map((item, index) => [item.id, index]));
}

/**
 * Put the cursor in the search box, optionally with the first typed character already in it.
 * @param {Object} s - the state of the picker.
 * @param {string} seed - text to start the search with.
 */
function focusSearch(s, seed) {
  s.query = seed;
  s.input.value = seed;
  render(s);
  s.input.focus();
  s.input.setSelectionRange(seed.length, seed.length);
}

/**
 * Give the picker other classes (after a change in the project).
 * @param {Object} s - the state of the picker.
 * @param {Array<{id: string, name: string, color: string}>} next - the classes in project order.
 */
function setClasses(s, next) {
  s.classes = next;
  indexClasses(s);
  render(s);
}

/**
 * Show new counts, recent classes or the class of the image on screen, keeping the highlight.
 * @param {Object} s - the state of the picker.
 * @param {{counts?: Object<string, number>, recent?: string[], currentId?: string|null}} patch - what changes.
 */
function update(s, patch) {
  Object.assign(s, patch);
  render(s, false);
}
