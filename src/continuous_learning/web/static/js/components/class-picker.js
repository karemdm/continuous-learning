/**
 * The class picker: one search box (sticky on top), the classes used last, and the full list, in a panel that
 * scrolls. It is the only way classes are chosen, on the Label screen and in the dialogs of the Data screen, so
 * 5 classes and 500 classes behave the same way.
 *
 * Up to 30 classes they are wrapped chips (a big target each, the first nine with their number key); above
 * that the panel switches to a compact list with one class per line, which stays readable and fast with
 * hundreds of them. Typing filters by name (accents and case ignored, best matches first); the arrow keys move
 * through the matches, Enter picks, Esc clears the text. The list is a `listbox` driven from the search box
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
 * @param {string|null} [options.currentId] - the class that is "current" (marked with a check).
 * @param {boolean} [options.numbered=true] - show the number key (1 to 9) on the first nine classes.
 * @param {Function} options.onPick - called with the class that was chosen and how (`click` or `key`).
 * @param {Function} [options.onEscape] - called when Esc is pressed with nothing typed.
 * @param {Function} [options.onCreate] - makes a class from the text typed, `(name) => Promise`; it rejects
 *   with the refusal (shown under the button). Without it the picker only chooses.
 * @param {Function} [options.describe] - gives the accessible name of a class, `(class, count, place) => string`
 *   (`place` is its position in the project order, 0 for the first).
 * @returns {Object} the picker: `element`, `focusSearch(seed)`, `clearSearch()`, `hasQuery()`, `setClasses`,
 *   `setCounts`, `setRecent`, `setCurrent`, `refresh()` (texts again) and `visibleIds()`.
 */
export function createClassPicker({
  classes: initial,
  counts: initialCounts = {},
  recent: initialRecent = [],
  currentId: initialCurrent = null,
  numbered = true,
  onPick,
  onEscape,
  onCreate,
  describe = (item, count) => `${item.name}, ${t("ui.picker.images", { count })}`,
}) {
  counter += 1;
  const uid = `picker-${counter}`;
  let classes = initial;
  let counts = initialCounts;
  let recent = initialRecent;
  let currentId = initialCurrent;
  let positions = new Map();
  let shown = [];
  let active = null;
  let query = "";
  let creating = false;
  let createError = "";
  let armed = false; // the first Enter on "Create the class" only highlights it; the second one creates

  const input = el("input", {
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
  const status = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  const recentBox = el("div", { class: "picker-recent" });
  const heading = el("p", { class: "picker-section" });
  const list = el("ul", { class: "picker-list", role: "listbox", id: `${uid}-list` });
  const empty = el("div", { class: "picker-empty", hidden: true });
  const element = el(
    "div",
    { class: "picker" },
    el("div", { class: "picker-search" }, input, status),
    el("div", { class: "picker-scroll" }, recentBox, heading, list, empty),
  );

  /**
   * Choose a class: clear the text, take the focus off the box (so number keys work again) and tell the page.
   * @param {{id: string, name: string, color: string}} item - the class.
   * @param {"click"|"key"} how - with the pointer or with the keyboard (Enter in the search).
   */
  function pick(item, how) {
    clearSearch();
    input.blur();
    onPick(item, how);
  }

  /**
   * Build the row or chip of one class.
   * @param {{id: string, name: string, color: string}} item - the class.
   * @returns {HTMLElement} the list item.
   */
  function buildOption(item) {
    const place = positions.get(item.id) ?? 0;
    const count = counts[item.id] ?? 0;
    const option = el(
      "li",
      {
        class: "picker-option",
        role: "option",
        id: `${uid}-${item.id}`,
        "data-id": item.id,
        "aria-selected": String(item.id === currentId),
        "aria-label": describe(item, count, place),
        title: item.name,
        style: `--c: ${item.color}`,
      },
      numbered ? el("span", { class: place < KEYED ? "picker-key" : "picker-key picker-key-slot", "aria-hidden": "true", text: place < KEYED ? String(place + 1) : "" }) : null,
      classSwatch(item),
      el("span", { class: "picker-name", text: item.name }),
      el("span", { class: "picker-count", "aria-hidden": "true", title: t("ui.picker.count_hint"), text: formatNumber(count) }),
      item.id === currentId ? el("span", { class: "picker-current", "aria-hidden": "true" }, icon("check")) : null,
    );
    if (item.id === active) {
      option.classList.add("is-active");
    }
    return option;
  }

  /**
   * Draw the "recent" row (only with many classes, and not while searching).
   */
  function renderRecent() {
    const byId = new Map(classes.map((item) => [item.id, item]));
    const items = recent.map((id) => byId.get(id)).filter(Boolean).slice(0, RECENT_MAX);
    const visible = classes.length > RECENT_FROM && items.length > 0 && query === "";
    recentBox.hidden = !visible;
    if (!visible) {
      recentBox.replaceChildren();
      return;
    }
    recentBox.replaceChildren(
      el("p", { class: "picker-section", text: t("ui.picker.recent") }),
      el(
        "ul",
        { class: "picker-recent-list" },
        ...items.map((item, index) =>
          el(
            "li",
            {},
            el(
              "button",
              {
                type: "button",
                class: "picker-recent-item",
                style: `--c: ${item.color}`,
                title: item.name,
                "aria-label": describe(item, counts[item.id] ?? 0, positions.get(item.id) ?? 0),
                onclick: () => pick(item, "click"),
              },
              el("span", { class: "picker-key picker-key-shift", "aria-hidden": "true", text: `⇧${index + 1}` }),
              classSwatch(item),
              el("span", { class: "picker-name", text: item.name }),
            ),
          ),
        ),
      ),
    );
  }

  /**
   * Draw the list for the text typed so far.
   * @param {boolean} [resetActive=true] - highlight the best match (false keeps the highlighted class).
   */
  function render(resetActive = true) {
    element.dataset.compact = String(classes.length > COMPACT_ABOVE);
    shown = searchByName(classes, query);
    if (resetActive) {
      active = query === "" ? null : (shown[0]?.id ?? null);
    }
    renderRecent();
    list.replaceChildren(...shown.map(buildOption));
    empty.hidden = shown.length > 0;
    list.hidden = shown.length === 0;
    heading.hidden = query === "" && !(classes.length > COMPACT_ABOVE || !recentBox.hidden);
    heading.textContent = query === "" ? t("ui.picker.all", { count: classes.length }) : t("ui.picker.results", { count: shown.length });
    input.setAttribute("placeholder", t("ui.picker.search"));
    input.setAttribute("aria-label", t("ui.picker.search_label", { count: classes.length }));
    if (shown.length === 0) {
      const clear = el("button", { type: "button", class: "btn btn-secondary", text: t("ui.picker.clear"), onclick: () => { clearSearch(); input.focus(); } });
      const name = query.trim();
      const make = onCreate && name !== ""
        ? [
            el("button", { type: "button", class: `btn btn-primary picker-create${armed ? " is-armed" : ""}`, disabled: creating, onclick: create }, icon("plus"), el("span", { text: t("ui.picker.create", { name }) })),
            el("p", { class: "muted picker-create-hint", text: armed ? t("ui.picker.create_armed", { name }) : t("ui.picker.create_hint") }),
            createError ? el("p", { class: "field-error", role: "alert", text: createError }) : null,
          ].filter(Boolean)
        : [];
      empty.replaceChildren(el("p", { text: t("ui.picker.none", { query }) }), ...make, clear);
    }
    status.textContent = armed ? t("ui.picker.create_armed", { name: query.trim() }) : query === "" ? "" : t("ui.picker.results", { count: shown.length });
    input.setAttribute("aria-activedescendant", active ? `${uid}-${active}` : "");
  }

  /**
   * Move the highlight to another class and keep it on screen.
   * @param {string|null} id - the class id.
   */
  function setActive(id) {
    active = id;
    for (const option of list.children) {
      option.classList.toggle("is-active", option.dataset.id === id);
    }
    input.setAttribute("aria-activedescendant", id ? `${uid}-${id}` : "");
    document.getElementById(`${uid}-${id}`)?.scrollIntoView({ block: "nearest" });
  }

  /**
   * Make a class from the text typed and let the page use it (a refusal is shown under the button).
   * @returns {Promise<void>} resolves when the class was made or refused.
   */
  async function create() {
    armed = false;
    const name = query.trim();
    if (!onCreate || name === "" || creating) {
      return;
    }
    creating = true;
    createError = "";
    render(false);
    try {
      await onCreate(name);
      creating = false;
      clearSearch();
      input.blur();
    } catch (error) {
      creating = false;
      createError = errorText(error);
      render(false);
    }
  }

  /**
   * Empty the search box and show every class again.
   */
  function clearSearch() {
    query = "";
    armed = false;
    input.value = "";
    render();
  }

  input.addEventListener("input", () => {
    query = input.value;
    createError = "";
    armed = false;
    render();
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (shown.length === 0) {
        return;
      }
      const at = shown.findIndex((item) => item.id === active);
      const step = event.key === "ArrowDown" ? 1 : -1;
      const next = at === -1 ? (step === 1 ? 0 : shown.length - 1) : Math.max(0, Math.min(shown.length - 1, at + step));
      setActive(shown[next].id);
    } else if (event.key === "Enter") {
      event.preventDefault();
      const chosen = shown.find((item) => item.id === active) ?? (query === "" ? null : shown[0]);
      if (chosen) {
        pick(chosen, "key");
      } else if (shown.length === 0 && onCreate && query.trim() !== "") {
        if (armed) {
          create();
        } else {
          armed = true;  // a typo plus Enter must not make a class: highlight the option and say so
          render(false);
          empty.querySelector(".picker-create")?.scrollIntoView({ block: "nearest" });
        }
      }
    } else if (event.key === "Escape") {
      if (query !== "") {
        event.preventDefault();
        event.stopPropagation();
        clearSearch();
      } else {
        input.blur();
        onEscape?.();
      }
    }
  });
  list.addEventListener("click", (event) => {
    const option = event.target.closest(".picker-option");
    const item = option && classes.find((candidate) => candidate.id === option.dataset.id);
    if (item) {
      pick(item, "click");
    }
  });
  // a mouse press on a row must not take the focus away from the search box mid-typing
  list.addEventListener("mousedown", (event) => event.preventDefault());

  /**
   * Set the positions of the classes (their number keys) from the order of the list.
   */
  function indexClasses() {
    positions = new Map(classes.map((item, index) => [item.id, index]));
  }

  indexClasses();
  render();

  return {
    element,
    /**
     * Put the cursor in the search box, optionally with the first typed character already in it.
     * @param {string} [seed=""] - text to start the search with.
     */
    focusSearch(seed = "") {
      query = seed;
      input.value = seed;
      render();
      input.focus();
      input.setSelectionRange(seed.length, seed.length);
    },
    clearSearch,
    hasQuery: () => query !== "",
    /**
     * Give the picker other classes (after a change in the project).
     * @param {Array<{id: string, name: string, color: string}>} next - the classes in project order.
     */
    setClasses(next) {
      classes = next;
      indexClasses();
      render();
    },
    /**
     * Show new counts on the classes.
     * @param {Object<string, number>} next - images per class id.
     */
    setCounts(next) {
      counts = next;
      render(false);
    },
    /**
     * Set the recent classes.
     * @param {string[]} next - class ids, newest first.
     */
    setRecent(next) {
      recent = next;
      render(false);
    },
    /**
     * Mark the class of the image on screen.
     * @param {string|null} id - the class id, or null for none.
     */
    setCurrent(id) {
      currentId = id;
      render(false);
    },
    /**
     * Write the texts again (after a language change).
     */
    refresh: () => render(false),
    visibleIds: () => shown.map((item) => item.id),
  };
}
