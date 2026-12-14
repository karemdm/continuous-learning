/**
 * The flags and checks of the Data page: the chips Flagged / Checked / Not checked (with their counts) after the
 * saved filters, the Flag button of the selection bar (a dialog with an optional one-line note, and Unflag), the
 * flag row of the viewer and the badge on each tile. A change made in one place is written into the images already
 * on screen, so every tile shows it at once. A flag never changes what the model learns or how it is measured.
 * @module components/data/data-flags
 */

import { ApiError, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { showToast } from "../../shell/toast.js";
import { FLAG_NOTE_MAX, NO_MARKS, addFlag, applyFlagChange, flagTitle, marksChosen, paintTileFlag, readMarks, removeFlag } from "../image-flags.js";
import { paintTileTags } from "../image-tags.js";
import { gridScope } from "./data-state.js";

/** The chips of the filter: what each asks for, and the key of its name and of its count in `readMarks`. */
const CHIPS = [
  { id: "flagged", marks: { flagged: true }, text: "ui.flags.filter_flagged", count: "flagged" },
  { id: "checked", marks: { checked: true }, text: "ui.flags.filter_checked", count: "checked" },
  { id: "not_checked", marks: { checked: false }, text: "ui.flags.filter_not_checked", count: "not_checked" },
];

/**
 * Draw the tags and the flag of an image on its tile (the `decorate` of the grid).
 * @param {HTMLElement} cell - the tile.
 * @param {Object} image - the image.
 */
export function markDecorate(cell, image) {
  paintTileTags(cell, image);
  paintTileFlag(cell, image);
}

/**
 * Build the chips of the filter (after the saved filters) and the Flag button of the selection bar.
 * @param {Object} s - the state of the page.
 */
export function buildFlags(s) {
  const { q } = s;
  s.markChips = CHIPS.map((chip) => {
    const button = el("button", { type: "button", class: "chip flag-chip", "data-marks": chip.id, "aria-pressed": "false", title: t("ui.flags.filter_help") }, el("span", { class: "flag-chip-text" }));
    button.addEventListener("click", () => toggleChip(s, chip));
    return { chip, button };
  });
  const group = el("div", { class: "flag-filter", role: "group", "aria-label": t("ui.flags.filter") }, ...s.markChips.map((item) => item.button));
  q("#data-class-filters .data-filter-row").insertBefore(group, s.legend.element);
  const label = t("ui.flags.button");
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: "selection-flag", title: t("ui.flags.tooltip"), "aria-label": label }, icon("flag"), el("span", { class: "selection-flag-text", text: label }));
  button.addEventListener("click", () => openSelectionFlag(s));
  q("#selection-bar").insertBefore(button, q("#selection-remove"));
  paintChips(s);
  readCounts(s);
}

/**
 * Read the counts of the chips again.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when they are drawn.
 */
export async function readCounts(s) {
  try {
    s.markCounts = await readMarks(s.project.id, s.project.type);
  } catch {
    s.markCounts = null;  // the chips keep their names without a count
  }
  paintChips(s);
}

/**
 * Write the chips: the name with the count, pressed when chosen.
 * @param {Object} s - the state of the page.
 */
function paintChips(s) {
  for (const { chip, button } of s.markChips ?? []) {
    const count = s.markCounts?.[chip.count];
    const name = t(chip.text);
    button.querySelector(".flag-chip-text").textContent = count === undefined ? name : t("ui.flags.filter_count", { name, number: formatNumber(count) });
    const pressed = chip.marks.flagged ? s.marks.flagged : s.marks.checked === chip.marks.checked;
    button.setAttribute("aria-pressed", String(pressed));
  }
}

/**
 * Press or release a chip: Flagged adds to the other filters; Checked and Not checked take each other's place.
 * @param {Object} s - the state of the page.
 * @param {{marks: Object}} chip - the chip.
 */
function toggleChip(s, chip) {
  if (chip.marks.flagged) {
    setMarks(s, { ...s.marks, flagged: !s.marks.flagged });
    return;
  }
  setMarks(s, { ...s.marks, checked: s.marks.checked === chip.marks.checked ? null : chip.marks.checked });
}

/**
 * Filter the list by flag and check.
 * @param {Object} s - the state of the page.
 * @param {{flagged: boolean, checked: boolean|null}} marks - the marks chosen.
 */
export function setMarks(s, marks) {
  s.marks = { flagged: Boolean(marks.flagged), checked: marks.checked ?? null };
  paintChips(s);
  s.grid.setScope(gridScope(s, s.scope));
}

/**
 * Take the filter by flag and check away (the button of an empty list, or Show everything).
 * @param {Object} s - the state of the page.
 * @param {boolean} [reload=true] - read the list again.
 */
export function clearMarks(s, reload = true) {
  s.marks = NO_MARKS;
  paintChips(s);
  if (reload) {
    s.grid.setScope(gridScope(s, s.scope));
  }
}

/**
 * Show a change of flags on the page: the images already read and their tiles, the counts and, when the list
 * is filtered by flag, the list again (an image may no longer match).
 * @param {Object} s - the state of the page.
 * @param {{kind: string, ids: string[], note?: string}} change - what changed.
 */
export function onFlagChange(s, change) {
  const { grid } = s;
  const loaded = [...Array(grid.state().loaded).keys()].map((index) => grid.imageAt(index)).filter(Boolean);
  for (const image of applyFlagChange(loaded, change)) {
    const cell = grid.element.querySelector(`[data-id="${CSS.escape(image.id)}"]`);
    if (cell) {
      paintTileFlag(cell, image);
    }
  }
  readCounts(s);
  if (s.marks.flagged && change.kind === "remove") {
    s.grid.setScope(gridScope(s, s.scope));
  }
}

/**
 * Flag images with a note, or take their flag off, and show it.
 * @param {Object} s - the state of the page.
 * @param {{kind: string, ids: string[], note?: string}} change - `add` (with the note) or `remove`.
 * @param {HTMLElement} [failure] - where the reason goes when the API refuses (a toast when none).
 * @returns {Promise<boolean>} true when the change was saved.
 */
export async function saveFlag(s, change, failure = null) {
  try {
    const done = change.kind === "add" ? await addFlag(s.project.id, change.ids, change.note) : await removeFlag(s.project.id, change.ids);
    onFlagChange(s, { ...change, ids: change.kind === "add" ? change.ids : done });
    return true;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (failure) {
      failure.textContent = errorText(error);
    } else {
      showToast(errorText(error), { kind: "error" });
    }
    return false;
  }
}

/**
 * Make the box of the note: one line, at most `FLAG_NOTE_MAX` characters; Enter runs `onEnter`.
 * @param {string} id - the id of the box.
 * @param {Function} onEnter - what Enter does.
 * @returns {HTMLInputElement} the box.
 */
export function noteInput(id, onEnter) {
  const input = el("input", { type: "text", class: "input flag-note", id, maxlength: String(FLAG_NOTE_MAX), autocomplete: "off", placeholder: t("ui.flags.note_placeholder") });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      onEnter();
    }
  });
  return input;
}

/**
 * Open the dialog of the selected images: the note and Flag, with Unflag when some of them are flagged, or with
 * nothing selected how to start.
 * @param {Object} s - the state of the page.
 */
function openSelectionFlag(s) {
  const images = s.grid.selectedImages();
  const help = el("p", { class: "muted", text: t("ui.flags.help") });
  if (images.length === 0) {
    openDialog({ title: t("ui.flags.title"), body: el("div", { class: "form" }, help, el("p", { text: t("ui.flags.no_selection") })) });
    return;
  }
  const ids = images.map((image) => image.id);
  const flagged = images.filter((image) => image.flag).map((image) => image.id);
  const failure = el("p", { class: "field-error", role: "alert" });
  const notes = [...new Set(images.filter((image) => image.flag).map((image) => image.flag.note))];
  const flag = () => saveFlag(s, { kind: "add", ids, note: input.value }, failure).then((saved) => (saved ? undefined : false));
  const input = noteInput("flag-note-selection", () => dialog.element.querySelector(".dialog-foot .btn-primary")?.click());
  input.value = notes.length === 1 ? notes[0] : "";  // the note they share, ready to change
  const field = el("div", { class: "field" }, el("label", { class: "field-label", for: input.id, text: t("ui.flags.note_label") }), input, el("p", { class: "muted field-hint", text: t("ui.flags.note_hint", { max: formatNumber(FLAG_NOTE_MAX) }) }));
  const unflag = { label: t("ui.flags.unflag_n", { count: flagged.length, number: formatNumber(flagged.length) }), kind: "secondary", onClick: () => saveFlag(s, { kind: "remove", ids: flagged }, failure).then((saved) => (saved ? undefined : false)) };
  const dialog = openDialog({
    title: t("ui.flags.dialog_title", { count: ids.length, number: formatNumber(ids.length) }),
    body: el("div", { class: "form" }, help, field, failure),
    actions: [...(flagged.length > 0 ? [unflag] : []), { label: t("ui.flags.flag"), kind: "primary", onClick: flag }],
    initialFocus: ".flag-note",
  });
}

/**
 * Make the flag row of the viewer: with the image flagged, "Flagged" and its note with Unflag; else the box of the
 * note with Flag.
 * @param {Object} s - the state of the page.
 * @returns {{element: HTMLElement, show: Function}} the row; `show(image)` draws the flag of an image.
 */
export function lightboxFlag(s) {
  const v = { image: null };
  v.state = el("p", { class: "lightbox-flag-state", role: "status" });
  v.failure = el("p", { class: "field-error", role: "alert" });
  v.input = noteInput("flag-note-viewer", () => v.flag.click());
  v.flag = el("button", { type: "button", class: "btn btn-secondary btn-sm" }, icon("flag"), el("span", { text: t("ui.flags.flag") }));
  v.unflag = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.flags.unflag") });
  v.flag.addEventListener("click", () => saveFlag(s, { kind: "add", ids: [v.image.id], note: v.input.value }, v.failure).then(() => paintViewerFlag(v, true)));
  v.unflag.addEventListener("click", () => saveFlag(s, { kind: "remove", ids: [v.image.id] }, v.failure).then(() => paintViewerFlag(v, true)));
  v.add = el("div", { class: "lightbox-flag-add" }, el("label", { class: "field-label", for: v.input.id, text: t("ui.flags.note_label") }), v.input, v.flag);
  const element = el("section", { class: "lightbox-flag", "aria-label": t("ui.flags.title") }, v.state, v.add, v.unflag, v.failure);
  return {
    element,
    show: (image) => showViewerFlag(v, image),
  };
}

/**
 * Show the flag of another image in the viewer: an empty note box and no old error.
 * @param {Object} v - the row (its image and parts).
 * @param {Object|null} image - the image shown.
 */
function showViewerFlag(v, image) {
  v.image = image;
  v.failure.textContent = "";
  v.input.value = "";
  paintViewerFlag(v);
}

/**
 * Draw the flag row of the viewer for its image.
 * @param {Object} v - the row (its image and parts).
 * @param {boolean} [refocus=false] - give the focus to the control that took the place of the one pressed.
 */
function paintViewerFlag(v, refocus = false) {
  const flag = v.image?.flag ?? null;
  v.state.hidden = !flag;
  v.state.replaceChildren(...(flag ? [icon("flag"), el("span", { text: flagTitle(flag) })] : []));
  v.add.hidden = Boolean(flag) || !v.image;
  v.unflag.hidden = !flag;
  if (refocus) {
    (flag ? v.unflag : v.input).focus();
  }
}

/**
 * Put the parts of the viewer under the picture one above the other (the flag, then the tags).
 * @param {...{element: HTMLElement, show: Function}} parts - the parts.
 * @returns {{element: HTMLElement, show: Function}} one part that shows them all.
 */
export function stackParts(...parts) {
  return {
    element: el("div", { class: "lightbox-extra" }, ...parts.map((part) => part.element)),
    show: (image) => parts.forEach((part) => part.show(image)),
  };
}
