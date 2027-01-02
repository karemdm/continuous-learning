/**
 * The Shapes tab of the Label workspace: one 28 px row per box of the image on screen,
 * with the eye (hide or show the box; Shift+click shows only the class of the row), the class (swatch and full
 * name), where it came from and the Duplicate and Delete buttons. The eye and the buttons show on hover, on focus
 * and on the selected row (always on a touch screen), so the list is not a column of buttons. Hovering a row
 * highlights its box on the image and the other way round; clicking a row selects the box. The arrow keys move
 * between rows, Enter selects the box and Delete deletes it. The class colour is only the swatch: rows are never
 * tinted. The footer says whether the image is marked complete and lists the classes marked "not here", each with a
 * remove button. The eye in the header of the tab hides or shows every shape at once (the H key does the same); that
 * state is forgotten when the next image comes. The trash in the header deletes every box of the image, after asking.
 *
 * The boxes a model suggested and that wait for an answer follow the boxes of the person, one row each
 * with a dashed swatch and the level in words: the eye hides the suggestion on the image (it still waits), a click
 * selects it (the strip above the image then shows its answers), and Delete or its Reject button rejects it. So a
 * suggestion covered by another box can always be reached.
 *
 * Under the rows, three check boxes (Occluded, Truncated, Difficult) belong to the selected box or polygon, and a row
 * shows the flags that are on as one-letter marks after its size (`object-flags.js`).
 * @module components/shapes/shape-list
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { COARSE } from "../boxes/box-editor-state.js";
import { classSwatch } from "../class-chip.js";
import { createFlagBox, flagsText } from "../object-flags.js";
import { trackText } from "../object-tracks.js";
import { levelText } from "../provenance-chip.js";

const SOURCE_ICON = { human: "person", corrected: "edit" };
const GUESS = "sg:";  // the key of the row of a suggestion, apart from the ids of the boxes

/**
 * Give the key of a row: the id of a box, or the id of a suggestion with its own prefix.
 * @param {string} id - the id.
 * @param {boolean} guess - true for a suggestion.
 * @returns {string} the key.
 */
function rowKey(id, guess) {
  return guess ? `${GUESS}${id}` : id;
}

/**
 * Split the keys of hidden rows into the ids of the boxes and the ids of the suggestions.
 * @param {Iterable<string>} keys - the keys (`rowKey`).
 * @returns {{boxes: Set<string>, guesses: Set<string>}} the two sets of ids.
 */
function splitKeys(keys) {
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
 * The default of `onHideAll`: nobody is told when the eye of the header is pressed.
 */
function ignoreHideAll() {}

/**
 * Create the list.
 * @param {Object} options - how it works.
 * @param {Function} options.classOf - gives the class of an id (`{id, name, color}`), or undefined.
 * @param {Function} options.describe - gives the accessible name of a row: `(box, guess)`.
 * @param {Function} options.sizeOf - gives the size of a box in pixels of the image, as text.
 * @param {Function} [options.detailOf] - gives the longer detail of the tooltip of a row (a polygon adds its points);
 *   `sizeOf` by default.
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js`: the words of polygons
 *   in a segmentation type); `t` by default.
 * @param {Function} options.onSelect - called with `(id, guess, extend)` when a row is chosen (guess: a suggestion;
 *   extend: `toggle` with Ctrl, `range` with Shift, else null).
 * @param {Function} options.onHover - called with `(id, guess)` of the hovered row, or `(null, false)`.
 * @param {Function} options.onDelete - called with `(id, guess)`: delete the box, or reject the suggestion.
 * @param {Function} options.onPresent - called with a class id whose "not here" mark is removed.
 * @param {Function} options.onDuplicate - called with the id of the box to duplicate.
 * @param {Function} options.onFlag - called with `(id, name, on)` when a flag of the selected box is ticked or cleared.
 * @param {Function} options.onVisibility - called with `(hidden, isolated, hiddenGuesses)` when the eyes change: the
 *   ids of the hidden boxes (a Set), the class shown alone (an id, or null) and the ids of the hidden suggestions.
 * @param {Function} [options.onHideAll] - called with true when the eye of the header hides every shape, with false
 *   when they are shown again.
 * @param {Function} [options.onDeleteAll] - called when the button of the header deletes every box of the image (it
 *   asks first); without it the header has no such button.
 * @param {HTMLElement|null} [options.extra] - a group shown under the flags of the selected object (the Track of a box).
 * @returns {Object} the list: `element`, `update(boxes, selectedId, marks, guesses, guessId)`, `setHover(id, guess)`,
 *   `count()`, `total()`, `refresh()`, `allHidden()`, `setAllHidden(on)` and `resetView()` (every box shown again, for the next
 *   image).
 */
export function createShapeList({ classOf, describe, sizeOf, detailOf = sizeOf, onSelect, onHover, onDelete, onPresent, onDuplicate, onFlag, onVisibility, onHideAll = ignoreHideAll, onDeleteAll = null, extra = null, words = t }) {
  const s = createState({ classOf, describe, sizeOf, detailOf, onSelect, onHover, onDelete, onPresent, onDuplicate, onFlag, onVisibility, onHideAll, onDeleteAll, extra, words });
  s.list.addEventListener("keydown", (event) => onListKey(s, event));
  paint(s);
  return {
    element: s.element,
    update: (next, selected, nextMarks = null, nextGuesses = [], nextGuessId = null) => update(s, next, selected, nextMarks, nextGuesses, nextGuessId),
    setHover: (id, guess = false) => setHover(s, id, guess),
    count: () => s.boxes.length,
    total: () => s.boxes.length + s.guesses.length,
    allHidden: () => s.allHidden,
    setAllHidden: (on) => setAllHidden(s, on),
    resetView: () => resetView(s),
    refresh: () => refresh(s),
  };
}

/**
 * Make the state of the list and its elements.
 * @param {Object} options - the options of `createShapeList`.
 * @returns {Object} the state: `guesses` are the suggestions waiting for an answer (`{id, class_id, bbox, level,
 *   edited}`), `hidden` the keys of the hidden rows, `isolated` the class shown alone and `marks` the marks of the
 *   image (`{complete, absent}`, or null).
 */
function createState(options) {
  const s = { ...options, boxes: [], guesses: [], selectedId: null, chosen: new Set(), guessId: null, hoverId: null, hidden: new Set(), isolated: null, allHidden: false, marks: null };
  s.footer = el("div", { class: "shape-footer" });
  s.title = el("h3", { class: "shape-list-title", "aria-live": "polite" });
  s.eyeAll = el("button", { type: "button", class: "btn btn-ghost btn-icon shape-eye-all", onclick: () => setAllHidden(s, !s.allHidden) });
  s.deleteAll = s.onDeleteAll ? el("button", { type: "button", class: "btn btn-ghost btn-sm shape-delete-all", onclick: () => s.onDeleteAll() }) : null;
  s.empty = el("p", { class: "muted shape-list-empty" });
  s.list = el("ul", { class: "shape-list", role: "listbox", "aria-multiselectable": "true" });
  s.flags = createFlagBox({ words: s.words, onToggle: s.onFlag });
  s.element = el("div", { class: "shape-panel" }, el("div", { class: "shape-head" }, s.title, el("span", { class: "shape-head-actions" }, s.eyeAll, s.deleteAll)), s.empty, s.list, s.flags.element, s.extra, s.footer);
  return s;
}

/**
 * Draw the eye of the header: closed while every shape is hidden.
 * @param {Object} s - the state of the list.
 */
function paintEyeAll(s) {
  const { eyeAll, allHidden } = s;
  const label = s.words(allHidden ? "ui.boxes.show_all" : "ui.boxes.hide_all");
  eyeAll.setAttribute("aria-pressed", String(allHidden));
  eyeAll.setAttribute("aria-label", label);
  eyeAll.title = label;
  eyeAll.disabled = s.boxes.length + s.guesses.length === 0 && !allHidden;
  eyeAll.replaceChildren(icon(allHidden ? "eye_off" : "eye"));
  if (s.deleteAll) {
    const label = s.words("ui.boxes.delete_all", { count: formatNumber(s.boxes.length) });
    s.deleteAll.textContent = s.words("ui.boxes.delete_all_short");
    s.deleteAll.setAttribute("aria-label", label);
    s.deleteAll.title = label;
    s.deleteAll.disabled = s.boxes.length === 0;
    s.deleteAll.hidden = s.boxes.length === 0;  // no button in words for nothing to delete
  }
}

/**
 * Hide every shape of the image, or show them again.
 * @param {Object} s - the state of the list.
 * @param {boolean} on - true to hide them all.
 */
function setAllHidden(s, on) {
  if (on === s.allHidden) {
    return;
  }
  s.allHidden = on;
  s.onHideAll(on);
  paintEyeAll(s);
}

/**
 * Tell the screen which boxes are hidden and which class is shown alone.
 * @param {Object} s - the state of the list.
 */
function showView(s) {
  const split = splitKeys(s.hidden);
  s.onVisibility(split.boxes, s.isolated, split.guesses);
}

/**
 * Hide a box or show it again; with Shift, show only the class of the box (again: every class).
 * @param {Object} s - the state of the list.
 * @param {Object} box - the box of the row.
 * @param {boolean} alone - true when the eye was pressed with Shift.
 * @param {boolean} guess - true for a suggestion.
 */
function toggleEye(s, box, alone, guess) {
  const key = rowKey(box.id, guess);
  if (alone) {
    s.isolated = s.isolated === box.class_id ? null : box.class_id;
    s.hidden = new Set();
  } else if (s.hidden.has(key)) {
    s.hidden.delete(key);
  } else {
    s.hidden.add(key);
  }
  showView(s);
  paint(s);
}

/**
 * Press the eye of a row (it must not choose the row).
 * @param {Object} s - the state of the list.
 * @param {MouseEvent} event - the click.
 * @param {Object} box - the box of the row.
 * @param {boolean} guess - true for a suggestion.
 */
function onEye(s, event, box, guess) {
  event.stopPropagation();
  toggleEye(s, box, event.shiftKey, guess);
}

/**
 * Build one action button of a row: it acts on its row without choosing it.
 * @param {string} name - the class name of the icon.
 * @param {string} iconName - the icon.
 * @param {string} label - the accessible name and tooltip.
 * @param {string} tab - the tabindex ("0" on the row that takes the focus).
 * @param {Function} onPress - called when it is pressed.
 * @returns {HTMLButtonElement} the button.
 */
function rowButton(name, iconName, label, tab, onPress) {
  return el("button", { type: "button", class: `btn btn-ghost btn-icon ${name}`, tabindex: tab, "aria-label": label, title: label, onclick: (event) => pressRow(event, onPress) }, icon(iconName));
}

/**
 * Press an action button of a row (it must not choose the row).
 * @param {MouseEvent} event - the click.
 * @param {Function} onPress - what the button does.
 */
function pressRow(event, onPress) {
  event.stopPropagation();
  onPress();
}

/**
 * Build the eye and the action buttons of a row: Reject for a suggestion, Duplicate and Delete for a box.
 * @param {Object} s - the state of the list.
 * @param {Object} box - the box.
 * @param {string} name - the class name.
 * @param {string} number - the place of the row ("#2"), so that rows of one class have different button names.
 * @param {string} tab - the tabindex of the buttons ("0" on the row that takes the focus).
 * @param {boolean} guess - true for a suggestion.
 * @returns {HTMLElement[]} the eye button and the group of the other buttons.
 */
function actionsOf(s, box, name, number, tab, guess) {
  const words = s.words;
  const off = s.hidden.has(rowKey(box.id, guess));
  const eye = el(
    "button",
    {
      type: "button",
      class: "btn btn-ghost btn-icon shape-eye",
      tabindex: tab,
      "aria-pressed": String(off),
      "aria-label": words("ui.boxes.hide_one", { name, number }),
      title: words("ui.boxes.hide_hint"),
      onclick: (event) => onEye(s, event, box, guess),
    },
    icon(off ? "eye_off" : "eye"),
  );
  const buttons = guess
    ? [rowButton("shape-reject", "close", words("ui.boxes.reject_one", { name, number }), tab, () => s.onDelete(box.id, true))]
    : [
      rowButton("shape-copy", "copy", words("ui.boxes.duplicate_one", { name, number }), tab, () => s.onDuplicate(box.id)),
      rowButton("shape-remove", "trash", words("ui.boxes.delete_one", { name, number }), tab, () => s.onDelete(box.id, false)),
    ];
  return [eye, el("span", { class: "shape-actions" }, ...buttons)];
}

/**
 * Build the chip of a class marked "not here".
 * @param {Object} s - the state of the list.
 * @param {string} classId - the class.
 * @returns {HTMLElement} the chip, with its button that removes the mark.
 */
function absentChip(s, classId) {
  const item = s.classOf(classId);
  const name = item ? item.name : classId;
  const remove = s.words("ui.boxes.absent.remove", { name });
  return el(
    "li",
    { class: "chip shape-absent" },
    item ? classSwatch(item) : null,
    el("span", { text: s.words("ui.boxes.absent.chip", { name }) }),
    el("button", { type: "button", class: "btn btn-ghost btn-icon", "aria-label": remove, title: remove, onclick: () => s.onPresent(classId) }, icon("close")),
  );
}

/**
 * Draw the footer: the state of the image and the classes marked "not here".
 * @param {Object} s - the state of the list.
 */
function paintFooter(s) {
  const { marks } = s;
  s.footer.hidden = marks === null;
  if (marks === null) {
    return;
  }
  const absent = marks.absent.map((classId) => absentChip(s, classId));
  s.footer.replaceChildren(
    el("p", { class: "shape-state" }, icon(marks.complete ? "check" : "question"), el("span", { text: t(marks.complete ? "ui.boxes.footer.complete" : "ui.boxes.footer.not_complete") })),
    ...(absent.length ? [el("ul", { class: "shape-absent-list", "aria-label": s.words("ui.boxes.absent.title") }, ...absent)] : []),
  );
}

/**
 * Lay out the details of a row as pieces kept whole on their line ("#2", "12 × 30 px, 2 pieces"), joined by " · ".
 * @param {string[]} texts - the details; empty ones are left out.
 * @returns {Node[]} the pieces and the separators between them.
 */
function metaParts(texts) {
  return texts.filter(Boolean).flatMap((text, at) => [...(at > 0 ? [" · "] : []), el("span", { text })]);
}

/**
 * Draw the rows again.
 * @param {Object} s - the state of the list.
 */
function paint(s) {
  const { boxes, guesses, words, list } = s;
  s.title.textContent = [
    words("ui.boxes.shapes.count", { count: boxes.length }),
    ...(s.chosen.size > 1 ? [words("ui.boxes.shapes.selected", { count: s.chosen.size })] : []),
    ...(guesses.length ? [words("ui.boxes.shapes.suggestions", { count: guesses.length })] : []),
  ].join(" · ");
  paintEyeAll(s);
  const total = boxes.length + guesses.length;
  // with nothing on the image the one sentence below says it: the title would repeat it
  s.title.hidden = total === 0;
  s.empty.hidden = total > 0;
  // a touch screen has no keys: the sentence names none
  const empty = window.matchMedia(COARSE).matches ? "ui.boxes.shapes.empty_touch" : "ui.boxes.shapes.empty";
  const none = s.marks?.complete ? "ui.boxes.shapes.empty_no_object" : empty;
  s.empty.textContent = words(none);
  list.setAttribute("aria-label", words("ui.boxes.shapes.title"));
  list.hidden = total === 0;
  const selectedKey = s.selectedId ?? (s.guessId === null ? null : rowKey(s.guessId, true));
  const rows = [...boxes.map((box) => ({ box, guess: false })), ...guesses.map((box) => ({ box, guess: true }))];
  list.replaceChildren(...rows.map(({ box, guess }, index) => paintRow(s, box, guess, selectedKey, index)));
  s.flags.show(s.selectedId === null ? null : boxes.find((box) => box.id === s.selectedId) ?? null);
}

/**
 * Build the row of a box or of a suggestion.
 * @param {Object} s - the state of the list.
 * @param {Object} box - the box, or the suggestion (`{id, class_id, bbox, level, track, edited}`: its track on a frame of a video).
 * @param {boolean} guess - true for a suggestion.
 * @param {string|null} selectedKey - the key of the selected row.
 * @param {number} index - the place of the row in the list.
 * @returns {HTMLElement} the row.
 */
function paintRow(s, box, guess, selectedKey, index) {
  const { words, sizeOf, detailOf } = s;
  const key = rowKey(box.id, guess);
  const item = s.classOf(box.class_id);
  const name = item ? item.name : box.class_id;
  const tab = key === selectedKey || (selectedKey === null && index === 0) ? "0" : "-1";
  const number = words("ui.boxes.shapes.number", { number: index + 1 });
  const marks = [trackText(box, words, true), guess ? "" : flagsText(box, words, true)].filter(Boolean).join(" ");
  const [eye, actions] = actionsOf(s, box, name, number, tab, guess);
  const source = guess
    ? el("span", { class: "shape-source shape-level muted", text: levelText(box.level), title: words("ui.boxes.shapes.suggested") })
    : el("span", { class: "shape-source muted", title: words(`ui.boxes.source.${box.source ?? "human"}`) }, icon(SOURCE_ICON[box.source ?? "human"] ?? "check"));
  const row = el(
    "li",
    {
      class: `shape-row${guess ? " is-suggestion" : ""}${guess && box.edited ? " is-edited" : ""}`,
      role: "option",
      tabindex: tab,
      "aria-selected": String(key === selectedKey || (!guess && s.chosen.has(box.id))),
      "aria-label": guess ? [trackText(box, words), s.describe(box, guess)].filter(Boolean).join(", ") : [s.describe(box, guess), trackText(box, words), flagsText(box, words)].filter(Boolean).join(", "),
      "data-box": box.id,
      "data-guess": guess ? "yes" : "no",
    },
    eye,
    classSwatch(item ?? { color: "transparent" }),
    el("span", { class: "shape-name", title: `${name} ${number}, ${detailOf(box)}` }, name, el("span", { class: "shape-meta muted" }, ...metaParts(guess ? [sizeOf(box), marks] : [number, sizeOf(box), marks]))),
    source,
    actions,
  );
  row.classList.toggle("is-hovered", key === s.hoverId);
  row.classList.toggle("is-hidden", s.hidden.has(key));
  row.addEventListener("click", (event) => s.onSelect(box.id, guess, extendOf(event)));
  row.addEventListener("pointerenter", () => s.onHover(box.id, guess));
  row.addEventListener("pointerleave", () => s.onHover(null, false));
  return row;
}

/**
 * Tell how a click on a row changes the selection: Ctrl (or Command) adds the box or takes it out, Shift adds every
 * box from the selected one to it, a plain click selects it alone.
 * @param {MouseEvent} event - the click.
 * @returns {"toggle"|"range"|null} the change, or null for a plain click.
 */
function extendOf(event) {
  if (event.ctrlKey || event.metaKey) {
    return "toggle";
  }
  return event.shiftKey ? "range" : null;
}

/**
 * Move the focus to a row: it and its buttons become the ones the Tab key lands on.
 * @param {Object} s - the state of the list.
 * @param {HTMLElement[]} rows - the rows.
 * @param {number} next - the place of the row.
 */
function focusRow(s, rows, next) {
  rows.forEach((row, index) => {
    row.setAttribute("tabindex", index === next ? "0" : "-1");
    for (const button of row.querySelectorAll(".shape-eye, .shape-actions > button")) {
      button.tabIndex = index === next ? 0 : -1;
    }
  });
  rows[next].focus();
  s.onHover(rows[next].dataset.box, rows[next].dataset.guess === "yes");
}

/**
 * Move between the rows with the arrows, Home and End; choose with Enter or Space; delete with Delete.
 * @param {Object} s - the state of the list.
 * @param {KeyboardEvent} event - the key.
 */
function onListKey(s, event) {
  const rows = [...s.list.children];
  const at = rows.indexOf(document.activeElement);
  if (at === -1) {
    return;
  }
  const moves = { ArrowDown: Math.min(rows.length - 1, at + 1), ArrowUp: Math.max(0, at - 1), Home: 0, End: rows.length - 1 };
  const chosen = event.key === "Enter" || event.key === " ";
  const deleted = event.key === "Delete" || event.key === "Backspace";
  if (!(event.key in moves) && !chosen && !deleted) {
    return;
  }
  event.preventDefault();
  event.stopPropagation();
  const { box, guess } = rows[at].dataset;
  if (chosen) {
    s.onSelect(box, guess === "yes");
  } else if (deleted) {
    s.onDelete(box, guess === "yes");
  } else {
    focusRow(s, rows, moves[event.key]);
  }
}

/**
 * Show the boxes of the image on screen.
 * @param {Object} s - the state of the list.
 * @param {Object[]} next - the boxes.
 * @param {string|string[]|null} selected - the id of the selected box, or the ids when several are selected.
 * @param {{complete: boolean, absent: string[]}|null} nextMarks - the marks of the image, or null.
 * @param {Object[]} nextGuesses - the suggestions waiting for an answer (`{id, class_id, bbox, level, edited}`).
 * @param {string|null} nextGuessId - the selected suggestion (its row is selected when no box is).
 */
function update(s, next, selected, nextMarks, nextGuesses, nextGuessId) {
  s.boxes = next;
  s.guesses = nextGuesses;
  s.guessId = nextGuessId;
  const keys = new Set([...next.map((box) => box.id), ...nextGuesses.map((box) => rowKey(box.id, true))]);
  const shown = new Set([...s.hidden].filter((key) => keys.has(key)));
  if (shown.size !== s.hidden.size) {
    s.hidden = shown;
    showView(s);
  }
  const ids = Array.isArray(selected) ? selected : [selected].filter((id) => id !== null && id !== undefined);
  s.chosen = new Set(ids);
  s.selectedId = ids.length === 1 ? ids[0] : null;
  s.marks = nextMarks;
  refresh(s);
  s.list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
}

/**
 * Highlight the row of a box or of a suggestion (the pointer is over it on the image).
 * @param {Object} s - the state of the list.
 * @param {string|null} id - the id, or null.
 * @param {boolean} guess - true for a suggestion.
 */
function setHover(s, id, guess) {
  s.hoverId = id === null ? null : rowKey(id, guess);
  for (const row of s.list.children) {
    row.classList.toggle("is-hovered", rowKey(row.dataset.box, row.dataset.guess === "yes") === s.hoverId);
  }
}

/**
 * Show every box again (the next image has other boxes).
 * @param {Object} s - the state of the list.
 */
function resetView(s) {
  setAllHidden(s, false);
  if (s.hidden.size > 0 || s.isolated !== null) {
    s.hidden = new Set();
    s.isolated = null;
    showView(s);
  }
}

/**
 * Draw the rows and the footer again.
 * @param {Object} s - the state of the list.
 */
function refresh(s) {
  paint(s);
  paintFooter(s);
}
