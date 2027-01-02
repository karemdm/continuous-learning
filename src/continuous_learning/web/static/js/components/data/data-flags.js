/**
 * The flags and checks of the Data page: the chips Flagged / Checked / Not checked / Open notes (with their counts) after the
 * saved filters and, on a type of boxes or of polygons and masks, the chip "Geometry issues (n)" (the images whose
 * objects the geometry checks flag, less the ignored ones; `?issues=1` of an import report presses it), the Flag button of the selection bar (a dialog with an optional one-line note, and Unflag), the
 * flag row of the viewer and the badge on each tile. A change made in one place is written into the images already
 * on screen, so every tile shows it at once. A flag never changes what the model learns or how it is measured.
 * @module components/data/data-flags
 */

import { api } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { isObjectType, typePath } from "../../shell/types.js";
import { createFlagRow, noteInput } from "../flag-row.js";
import { FLAG_NOTE_MAX, NO_MARKS, applyFlagChange, paintTileFlag, readMarks, sendFlag } from "../image-flags.js";
import { paintTileTags } from "../image-tags.js";
import { readSelectedImages } from "../selected-images.js";
import { addToMore } from "./data-selection-more.js";
import { gridScope } from "./data-state.js";

/** The chips of the filter: what each asks for, the keys of its name and tooltip, and its count. */
export const CHIPS = [
  {
    id: "flagged",
    marks: { flagged: true },
    text: "ui.flags.filter_flagged",
    help: "ui.flags.filter_flagged_help",
    count: "flagged",
  },
  {
    id: "notes",
    marks: { notes: true },
    text: "ui.notes.filter",
    help: "ui.notes.filter_help",
    count: "open_notes",
  },
  {
    id: "checked",
    marks: { checked: true },
    text: "ui.flags.filter_checked",
    help: "ui.flags.filter_checked_help",
    count: "checked",
  },
  {
    id: "not_checked",
    marks: { checked: false },
    text: "ui.flags.filter_not_checked",
    help: "ui.flags.filter_not_checked_help",
    count: "not_checked",
  },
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
    const attributes = { type: "button", class: "chip flag-chip", "data-marks": chip.id };
    const text = el("span", { class: "flag-chip-text" });
    const button = el("button", { ...attributes, "aria-pressed": "false", title: t(chip.help) }, text);
    button.addEventListener("click", () => toggleChip(s, chip));
    return { chip, button };
  });
  s.issuesChip = isObjectType(s.project.type) ? el("button", { type: "button", class: "chip flag-chip issues-chip", "data-marks": "issues", "aria-pressed": "false", title: t("ui.checks.chip_help") }, icon("geometry"), el("span", { class: "flag-chip-text" })) : null;
  s.issuesChip?.addEventListener("click", () => setMarks(s, { ...s.marks, issues: !s.marks.issues }));
  const group = el("div", { class: "flag-filter", role: "group", "aria-label": t("ui.flags.filter") }, ...s.markChips.map((item) => item.button), s.issuesChip);
  q("#data-class-filters .data-filter-row").insertBefore(group, s.legend.element);
  const label = t("ui.flags.button");
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: "selection-flag", title: t("ui.flags.tooltip"), "aria-label": label }, icon("flag"), el("span", { class: "selection-flag-text", text: label }));
  button.addEventListener("click", () => openSelectionFlag(s));
  addToMore(s, button);
  paintChips(s);
  readCounts(s);
}

/**
 * Write the chips and the Flag button of the selection bar again, in the new language.
 * @param {Object} s - the state of the page.
 */
export function paintFlagsLanguage(s) {
  s.markChips?.[0]?.button.parentElement?.setAttribute("aria-label", t("ui.flags.filter"));
  s.issuesChip?.setAttribute("title", t("ui.checks.chip_help"));
  const button = s.q("#selection-flag");
  if (button) {
    const label = t("ui.flags.button");
    button.title = t("ui.flags.tooltip");
    button.setAttribute("aria-label", label);
    button.querySelector(".selection-flag-text").textContent = label;
  }
  paintChips(s);
}

/**
 * Read the counts of the chips again, for the classes chosen in the filter.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when they are drawn.
 */
export async function readCounts(s) {
  try {
    s.markCounts = await readMarks(s.project.id, s.project.type, s.filter.classIds ?? []);
  } catch {
    s.markCounts = null;  // the chips keep their names without a count
  }
  paintChips(s);
  if (s.issuesChip) {
    try {
      s.issueCount = (await api(`${typePath(s.project.id, s.project.type)}/geometry-issues?limit=0`, { quiet: true })).image_count;
    } catch {
      s.issueCount = undefined;  // the chip keeps its name without a count
    }
    paintChips(s);
  }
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
    button.title = t(chip.help);
    button.setAttribute("aria-pressed", String(chipPressed(s, chip)));
  }
  paintIssues(s);
}

/**
 * Tell whether a chip is pressed: Flagged and Open notes alone, Checked and Not checked by the check chosen.
 * @param {Object} s - the state of the page.
 * @param {{marks: Object}} chip - the chip.
 * @returns {boolean} true when the list is filtered by it.
 */
export function chipPressed(s, chip) {
  if (chip.marks.notes) {
    return Boolean(s.marks.notes);
  }
  return chip.marks.flagged ? s.marks.flagged : s.marks.checked === chip.marks.checked;
}

/**
 * Write the chip of the geometry issues, with its count, pressed when chosen.
 * @param {Object} s - the state of the page.
 */
function paintIssues(s) {
  if (s.issuesChip) {
    const name = t("ui.checks.chip");
    s.issuesChip.querySelector(".flag-chip-text").textContent = s.issueCount === undefined ? name : t("ui.flags.filter_count", { name, number: formatNumber(s.issueCount) });
    s.issuesChip.setAttribute("aria-pressed", String(Boolean(s.marks.issues)));
    s.issuesChip.hidden = s.issueCount === 0 && !s.marks.issues;  // nothing to find: the chip comes back with a problem
  }
}

/**
 * Press or release a chip: Flagged and Open notes add to the other filters; Checked and Not checked take each other's place.
 * @param {Object} s - the state of the page.
 * @param {{marks: Object}} chip - the chip.
 */
export function toggleChip(s, chip) {
  if (chip.marks.notes) {
    setMarks(s, { ...s.marks, notes: !s.marks.notes });
    return;
  }
  if (chip.marks.flagged) {
    setMarks(s, { ...s.marks, flagged: !s.marks.flagged });
    return;
  }
  setMarks(s, { ...s.marks, checked: s.marks.checked === chip.marks.checked ? null : chip.marks.checked });
}

/**
 * Filter the list by flag and check.
 * @param {Object} s - the state of the page.
 * @param {{flagged: boolean, checked: boolean|null, issues?: boolean, notes?: boolean}} marks - the marks chosen.
 */
export function setMarks(s, marks) {
  putMarks(s, marks);
  s.grid.setScope(gridScope(s, s.scope));
}

/**
 * Put marks on the page state and its chips, without reading the list (a saved filter reads it once after).
 * @param {Object} s - the state of the page.
 * @param {{flagged?: boolean, checked?: boolean|null, issues?: boolean, notes?: boolean}} marks - the marks chosen.
 */
export function putMarks(s, marks) {
  s.marks = { flagged: Boolean(marks.flagged), checked: marks.checked ?? null, issues: Boolean(marks.issues), notes: Boolean(marks.notes) };
  paintChips(s);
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
function onFlagChange(s, change) {
  const { grid } = s;
  const loaded = grid.loadedImages();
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
export function saveFlag(s, change, failure = null) {
  return sendFlag(s.project.id, change, failure, (done) => onFlagChange(s, done));
}

/**
 * Open the dialog of the selected images: the note and Flag, with Unflag when some of them are flagged, or with
 * nothing selected how to start. The images not read yet (after "Select all") are read first.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the dialog is open.
 */
async function openSelectionFlag(s) {
  const images = await readSelectedImages(s.grid);
  if (!images) {
    return;
  }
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
  return createFlagRow({ id: "flag-note-viewer", save: (change, failure) => saveFlag(s, change, failure) });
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
