/**
 * The Shapes tab of the Label workspace (design of issue #202, 3.4): one 28 px row per box of the image on screen,
 * with the eye (hide or show the box; Shift+click shows only the class of the row), the class (swatch and full
 * name), where it came from and the "more" menu (duplicate, delete). The eye and the menu show on hover, on focus
 * and on the selected row (always on a touch screen), so the list is not a column of buttons. Hovering a row
 * highlights its box on the image and the other way round; clicking a row selects the box. The arrow keys move
 * between rows, Enter selects the box and Delete deletes it. The class colour is only the swatch: rows are never
 * tinted. The footer says whether the image is marked complete and lists the classes marked "not here", each with a
 * remove button. The eye in the header of the tab hides or shows every shape at once (the H key does the same); that
 * state is forgotten when the next image comes.
 *
 * The boxes a model suggested and that wait for an answer follow the boxes of the person (issue #627), one row each
 * with a dashed swatch and the level in words: the eye hides the suggestion on the image (it still waits), a click
 * selects it (the strip above the image then shows its answers), and Delete or the "more" menu rejects it. So a
 * suggestion covered by another box can always be reached.
 * @module components/shape-list
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classSwatch } from "./class-chip.js";
import { createMenu } from "./menu.js";
import { levelText } from "./provenance-chip.js";

const SOURCE_ICON = { human: "person", corrected: "edit" };
const MENU_GAP = 4;
const GUESS = "sg:";  // the key of the row of a suggestion, apart from the ids of the boxes

/**
 * Give the key of a row: the id of a box, or the id of a suggestion with its own prefix.
 * @param {string} id - the id.
 * @param {boolean} guess - true for a suggestion.
 * @returns {string} the key.
 */
export function rowKey(id, guess) {
  return guess ? `${GUESS}${id}` : id;
}

/**
 * Split the keys of hidden rows into the ids of the boxes and the ids of the suggestions.
 * @param {Iterable<string>} keys - the keys (`rowKey`).
 * @returns {{boxes: Set<string>, guesses: Set<string>}} the two sets of ids.
 */
export function splitKeys(keys) {
  const boxes = new Set();
  const guesses = new Set();
  for (const key of keys) {
    if (key.startsWith(GUESS)) {
      guesses.add(key.slice(GUESS.length));
    } else {
      boxes.add(key);
    }
  }
  return { boxes, guesses };
}

/**
 * Create the list.
 * @param {Object} options - how it works.
 * @param {Function} options.classOf - gives the class of an id (`{id, name, color}`), or undefined.
 * @param {Function} options.describe - gives the accessible name of a row: `(box, guess)`.
 * @param {Function} options.sizeOf - gives the size of a box in pixels of the image, as text.
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js`: the words of polygons
 *   in a segmentation type); `t` by default.
 * @param {Function} options.onSelect - called with `(id, guess)` when a row is chosen (guess: a suggestion).
 * @param {Function} options.onHover - called with `(id, guess)` of the hovered row, or `(null, false)`.
 * @param {Function} options.onDelete - called with `(id, guess)`: delete the box, or reject the suggestion.
 * @param {Function} options.onPresent - called with a class id whose "not here" mark is removed.
 * @param {Function} options.onDuplicate - called with the id of the box to duplicate.
 * @param {Function} options.onVisibility - called with `(hidden, isolated, hiddenGuesses)` when the eyes change: the
 *   ids of the hidden boxes (a Set), the class shown alone (an id, or null) and the ids of the hidden suggestions.
 * @param {Function} [options.onHideAll] - called with true when the eye of the header hides every shape, with false
 *   when they are shown again.
 * @returns {Object} the list: `element`, `update(boxes, selectedId, marks, guesses, guessId)`, `setHover(id, guess)`,
 *   `count()`, `total()`, `refresh()`, `allHidden()`, `setAllHidden(on)` and `resetView()` (every box shown again, for the next
 *   image).
 */
export function createShapeList({ classOf, describe, sizeOf, onSelect, onHover, onDelete, onPresent, onDuplicate, onVisibility, onHideAll = () => {}, words = t }) {
  let boxes = [];
  /** The suggestions waiting for an answer: `{id, class_id, bbox, level, edited}`. */
  let guesses = [];
  let selectedId = null;
  let guessId = null;
  let hoverId = null;
  let hidden = new Set();
  let isolated = null;
  let allHidden = false;
  /** @type {{complete: boolean, absent: string[]}|null} */
  let marks = null;
  const footer = el("div", { class: "shape-footer" });
  const title = el("h3", { class: "shape-list-title", "aria-live": "polite" });
  const eyeAll = el("button", { type: "button", class: "btn btn-ghost btn-icon shape-eye-all", onclick: () => setAllHidden(!allHidden) });
  const head = el("div", { class: "shape-head" }, title, eyeAll);
  const empty = el("p", { class: "muted shape-list-empty" });
  const list = el("ul", { class: "shape-list", role: "listbox" });
  const element = el("div", { class: "shape-panel" }, head, empty, list, footer);

  /**
   * Draw the eye of the header: closed while every shape is hidden.
   */
  function paintEyeAll() {
    const label = t(allHidden ? "ui.boxes.show_all" : "ui.boxes.hide_all");
    eyeAll.setAttribute("aria-pressed", String(allHidden));
    eyeAll.setAttribute("aria-label", label);
    eyeAll.title = label;
    eyeAll.disabled = boxes.length + guesses.length === 0 && !allHidden;
    eyeAll.replaceChildren(icon(allHidden ? "eye_off" : "eye"));
  }

  /**
   * Hide every shape of the image, or show them again.
   * @param {boolean} on - true to hide them all.
   */
  function setAllHidden(on) {
    if (on === allHidden) {
      return;
    }
    allHidden = on;
    onHideAll(on);
    paintEyeAll();
  }

  /**
   * Tell the screen which boxes are hidden and which class is shown alone.
   */
  function showView() {
    const split = splitKeys(hidden);
    onVisibility(split.boxes, isolated, split.guesses);
  }

  /**
   * Hide a box or show it again; with Shift, show only the class of the box (again: every class).
   * @param {Object} box - the box of the row.
   * @param {boolean} alone - true when the eye was pressed with Shift.
   * @param {boolean} guess - true for a suggestion.
   */
  function toggleEye(box, alone, guess) {
    const key = rowKey(box.id, guess);
    if (alone) {
      isolated = isolated === box.class_id ? null : box.class_id;
      hidden = new Set();
    } else if (hidden.has(key)) {
      hidden.delete(key);
    } else {
      hidden.add(key);
    }
    showView();
    paint();
  }

  /**
   * Open the menu of a row where the button is, outside the scrolling list so that no row clips it.
   * @param {HTMLElement} wrapper - the menu of the row.
   */
  function placeMenu(wrapper) {
    const menuList = wrapper.querySelector(".menu-list");
    const anchor = wrapper.getBoundingClientRect();
    menuList.style.position = "fixed";
    menuList.style.insetInlineStart = "auto";
    menuList.style.insetInlineEnd = `${Math.round(window.innerWidth - anchor.right)}px`;
    const room = window.innerHeight - anchor.bottom;
    const above = room < menuList.offsetHeight + MENU_GAP && anchor.top > room;
    menuList.style.insetBlockStart = above ? "auto" : `${Math.round(anchor.bottom + MENU_GAP)}px`;
    menuList.style.insetBlockEnd = above ? `${Math.round(window.innerHeight - anchor.top + MENU_GAP)}px` : "auto";
  }

  /**
   * Build the eye and the "more" button of a row.
   * @param {Object} box - the box.
   * @param {string} name - the class name.
   * @param {string} number - the place of the row ("#2"), so that rows of one class have different button names.
   * @param {string} tab - the tabindex of the buttons ("0" on the row that takes the focus).
   * @param {boolean} guess - true for a suggestion (its menu rejects it).
   * @returns {HTMLElement[]} the eye button and the menu.
   */
  function actionsOf(box, name, number, tab, guess) {
    const off = hidden.has(rowKey(box.id, guess));
    const eye = el(
      "button",
      {
        type: "button",
        class: "btn btn-ghost btn-icon shape-eye",
        tabindex: tab,
        "aria-pressed": String(off),
        "aria-label": words("ui.boxes.hide_one", { name, number }),
        title: words("ui.boxes.hide_hint"),
        onclick: (event) => {
          event.stopPropagation();
          toggleEye(box, event.shiftKey, guess);
        },
      },
      icon(off ? "eye_off" : "eye"),
    );
    const more = createMenu({
      label: words("ui.boxes.more_one", { name, number }),
      items: guess
        ? [{ label: t("ui.review.reject"), icon: "close", danger: true, onSelect: () => onDelete(box.id, true) }]
        : [
          { label: words("ui.boxes.duplicate"), icon: "copy", onSelect: () => onDuplicate(box.id) },
          { label: words("ui.boxes.delete"), icon: "trash", danger: true, onSelect: () => onDelete(box.id, false) },
        ],
    });
    more.classList.add("shape-more");
    const button = more.querySelector("button");
    button.tabIndex = Number(tab);
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      placeMenu(more);
    });
    return [eye, more];
  }

  /**
   * Draw the footer: the state of the image and the classes marked "not here".
   */
  function paintFooter() {
    footer.hidden = marks === null;
    if (marks === null) {
      return;
    }
    const absent = marks.absent.map((classId) => {
      const item = classOf(classId);
      const name = item ? item.name : classId;
      return el(
        "li",
        { class: "chip shape-absent" },
        item ? classSwatch(item) : null,
        el("span", { text: words("ui.boxes.absent.chip", { name }) }),
        el("button", { type: "button", class: "btn btn-ghost btn-icon", "aria-label": words("ui.boxes.absent.remove", { name }), title: words("ui.boxes.absent.remove", { name }), onclick: () => onPresent(classId) }, icon("close")),
      );
    });
    footer.replaceChildren(
      el("p", { class: "shape-state" }, icon(marks.complete ? "check" : "question"), el("span", { text: t(marks.complete ? "ui.boxes.footer.complete" : "ui.boxes.footer.not_complete") })),
      ...(absent.length ? [el("ul", { class: "shape-absent-list", "aria-label": words("ui.boxes.absent.title") }, ...absent)] : []),
    );
  }

  /**
   * Draw the rows again.
   */
  function paint() {
    title.textContent = guesses.length
      ? `${words("ui.boxes.shapes.count", { count: boxes.length })} · ${words("ui.boxes.shapes.suggestions", { count: guesses.length })}`
      : words("ui.boxes.shapes.count", { count: boxes.length });
    paintEyeAll();
    const total = boxes.length + guesses.length;
    empty.hidden = total > 0;
    empty.textContent = words("ui.boxes.shapes.empty");
    list.setAttribute("aria-label", words("ui.boxes.shapes.title"));
    list.hidden = total === 0;
    const selectedKey = selectedId ?? (guessId === null ? null : rowKey(guessId, true));
    const rows = [...boxes.map((box) => ({ box, guess: false })), ...guesses.map((box) => ({ box, guess: true }))];
    list.replaceChildren(...rows.map(({ box, guess }, index) => paintRow(box, guess, selectedKey, index)));
  }

  /**
   * Build the row of a box or of a suggestion.
   * @param {Object} box - the box, or the suggestion (`{id, class_id, bbox, level, edited}`).
   * @param {boolean} guess - true for a suggestion.
   * @param {string|null} selectedKey - the key of the selected row.
   * @param {number} index - the place of the row in the list.
   * @returns {HTMLElement} the row.
   */
  function paintRow(box, guess, selectedKey, index) {
    const key = rowKey(box.id, guess);
    const item = classOf(box.class_id);
    const name = item ? item.name : box.class_id;
    const tab = key === selectedKey || (selectedKey === null && index === 0) ? "0" : "-1";
    const number = words("ui.boxes.shapes.number", { number: index + 1 });
    const [eye, more] = actionsOf(box, name, number, tab, guess);
    const source = guess
      ? el("span", { class: "shape-source shape-level muted", text: levelText(box.level), title: words("ui.boxes.shapes.suggested") })
      : el("span", { class: "shape-source muted", title: words(`ui.boxes.source.${box.source ?? "human"}`) }, icon(SOURCE_ICON[box.source ?? "human"] ?? "check"));
    const row = el(
      "li",
      {
        class: `shape-row${guess ? " is-suggestion" : ""}${guess && box.edited ? " is-edited" : ""}`,
        role: "option",
        tabindex: tab,
        "aria-selected": String(key === selectedKey),
        "aria-label": describe(box, guess),
        "data-box": box.id,
        "data-guess": guess ? "yes" : "no",
      },
      eye,
      classSwatch(item ?? { color: "transparent" }),
      el("span", { class: "shape-name", title: `${name} ${number}, ${sizeOf(box)}` }, name, el("span", { class: "shape-meta muted" }, guess ? sizeOf(box) : `${number} · ${sizeOf(box)}`)),
      source,
      more,
    );
    row.classList.toggle("is-hovered", key === hoverId);
    row.classList.toggle("is-hidden", hidden.has(key));
    row.addEventListener("click", () => onSelect(box.id, guess));
    row.addEventListener("pointerenter", () => onHover(box.id, guess));
    row.addEventListener("pointerleave", () => onHover(null, false));
    return row;
  }

  list.addEventListener("keydown", (event) => {
    const rows = [...list.children];
    const at = rows.indexOf(document.activeElement);
    if (at === -1) {
      return;
    }
    let next = null;
    if (event.key === "ArrowDown") {
      next = Math.min(rows.length - 1, at + 1);
    } else if (event.key === "ArrowUp") {
      next = Math.max(0, at - 1);
    } else if (event.key === "Home") {
      next = 0;
    } else if (event.key === "End") {
      next = rows.length - 1;
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      event.stopPropagation();
      onSelect(rows[at].dataset.box, rows[at].dataset.guess === "yes");
      return;
    } else if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault();
      event.stopPropagation();
      onDelete(rows[at].dataset.box, rows[at].dataset.guess === "yes");
      return;
    }
    if (next !== null) {
      event.preventDefault();
      event.stopPropagation();
      rows.forEach((row, index) => {
        row.setAttribute("tabindex", index === next ? "0" : "-1");
        for (const button of row.querySelectorAll(".shape-eye, .shape-more > button")) {
          button.tabIndex = index === next ? 0 : -1;
        }
      });
      rows[next].focus();
      onHover(rows[next].dataset.box, rows[next].dataset.guess === "yes");
    }
  });

  paint();
  return {
    element,
    /**
     * Show the boxes of the image on screen.
     * @param {Object[]} next - the boxes.
     * @param {string|null} selected - the id of the selected box.
     * @param {{complete: boolean, absent: string[]}|null} [nextMarks] - the marks of the image, or null.
     * @param {Object[]} [nextGuesses] - the suggestions waiting for an answer (`{id, class_id, bbox, level, edited}`).
     * @param {string|null} [nextGuessId] - the selected suggestion (its row is selected when no box is).
     */
    update(next, selected, nextMarks = null, nextGuesses = [], nextGuessId = null) {
      boxes = next;
      guesses = nextGuesses;
      guessId = nextGuessId;
      const keys = new Set([...next.map((box) => box.id), ...nextGuesses.map((box) => rowKey(box.id, true))]);
      const shown = new Set([...hidden].filter((key) => keys.has(key)));
      if (shown.size !== hidden.size) {
        hidden = shown;
        showView();
      }
      selectedId = selected;
      marks = nextMarks;
      paint();
      paintFooter();
      list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
    },
    /**
     * Highlight the row of a box or of a suggestion (the pointer is over it on the image).
     * @param {string|null} id - the id, or null.
     * @param {boolean} [guess=false] - true for a suggestion.
     */
    setHover(id, guess = false) {
      hoverId = id === null ? null : rowKey(id, guess);
      for (const row of list.children) {
        row.classList.toggle("is-hovered", rowKey(row.dataset.box, row.dataset.guess === "yes") === hoverId);
      }
    },
    count: () => boxes.length,
    /** Count the rows: the boxes and the suggestions (the number of the tab). */
    total: () => boxes.length + guesses.length,
    allHidden: () => allHidden,
    setAllHidden,
    /** Show every box again (the next image has other boxes). */
    resetView() {
      setAllHidden(false);
      if (hidden.size > 0 || isolated !== null) {
        hidden = new Set();
        isolated = null;
        showView();
      }
    },
    refresh() {
      paint();
      paintFooter();
    },
  };
}
