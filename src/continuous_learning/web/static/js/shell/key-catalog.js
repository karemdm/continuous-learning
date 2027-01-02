/**
 * The keys of the shortcuts of a page that Settings must know before the page is opened (so they can be remapped and
 * checked for conflicts). The page registers its shortcut with the same `id` and takes the keys from here, so a
 * default is written once.
 *
 * `LABEL_PAGE_KEYS` lists the fixed keys of the Label screens (classes, tools, flags, review): they cannot be
 * remapped, but Settings refuses to give one of them to another command. The handlers of Label take their keys from
 * here too (`pageKey` for a plain key, `keyMatch` when the key also depends on the state of the screen, `keyIs` inside
 * a `match` function), so the list and the keyboard cannot drift apart.
 * @module shell/key-catalog
 */

import { t } from "./i18n.js";

/** Label: copy the objects of the previous labeled image, copy only some of them, and act on the track of an object. */
export const LABEL_KEYS = [
  { id: "label.copy_previous", codes: ["KeyD"], shift: true, label: "Shift + D", description: () => t("ui.boxes.keys.copy") },
  { id: "label.copy_some", codes: ["KeyS"], shift: true, label: "Shift + S", description: () => t("ui.boxes.keys.copy_pick") },
  // the tracks of the objects of a video: O as the Object of the Track field, I for interpolate, K / L back and ahead
  { id: "label.track_new", codes: ["KeyO"], shift: true, label: "Shift + O", description: () => t("ui.boxes.keys.track_new") },
  { id: "label.track_fill", codes: ["KeyI"], shift: true, label: "Shift + I", description: () => t("ui.boxes.keys.track_fill") },
  { id: "label.follow_back", codes: ["KeyK"], shift: true, label: "Shift + K", description: () => t("ui.boxes.keys.follow_back") },
  { id: "label.follow_ahead", codes: ["KeyL"], shift: true, label: "Shift + L", description: () => t("ui.boxes.keys.follow_ahead") },
];

/**
 * Write a key of a part of a page that answers its own keys while it has the focus (it asks `isHotkey`).
 * @param {string} scope - the part: `map`, `errors`, `compare` or `batch`.
 * @param {string} id - the name of the command.
 * @param {string} code - its `event.code` (Digit0 also takes Numpad0 until the key is changed).
 * @param {string} place - the translation key of the name of the part, for Settings.
 * @param {string} action - the translation key of what it does.
 * @param {Object} [params] - the values of the placeholders of `action`, themselves translation keys.
 * @returns {Object} the entry, for `declareHotkeys`.
 */
function scoped(scope, id, code, place, action, params = {}) {
  const codes = code.startsWith("Digit") ? [code, code.replace("Digit", "Numpad")] : [code];
  const description = () => t(action, Object.fromEntries(Object.entries(params).map(([name, key]) => [name, t(key)])));
  const title = () => t("ui.hotkeys.in_place", { place: t(place), action: description() });
  return { id, scope, codes, shift: false, label: code.replace(/^(Key|Digit)/, ""), description, title };
}

const MAP = "ui.curation.map.title";
const ERRORS = "ui.hotkeys.place.errors";

/** Keys of the parts of pages that answer their own keys while they have the focus: the Curation map, the errors of a
 * version of boxes in Evaluate, Compare of Models and the sample of "Accept the Likely". Their arrows, Space, +, − and
 * ? are fixed (the same on every layout, or found by their character). */
export const WIDGET_KEYS = [
  scoped("map", "map.select", "KeyV", MAP, "ui.curation.map.tool_click"),
  scoped("map", "map.box", "KeyB", MAP, "ui.curation.map.tool_box"),
  scoped("map", "map.lasso", "KeyL", MAP, "ui.curation.map.tool_lasso"),
  scoped("map", "map.pan", "KeyH", MAP, "ui.curation.map.tool_pan"),
  scoped("map", "map.fit", "Digit0", MAP, "ui.curation.map.fit"),
  scoped("map", "map.clusters", "KeyC", MAP, "ui.curation.map.show_clusters"),
  scoped("errors", "errors.next", "KeyJ", ERRORS, "ui.evaluate.errors.next"),
  scoped("errors", "errors.previous", "KeyK", ERRORS, "ui.evaluate.errors.previous"),
  scoped("errors", "errors.kind.extra", "Digit1", ERRORS, "ui.hotkeys.errors_kind", { kind: "ui.evaluate.errors.kind.extra" }),
  scoped("errors", "errors.kind.duplicate", "Digit2", ERRORS, "ui.hotkeys.errors_kind", { kind: "ui.evaluate.errors.kind.duplicate" }),
  scoped("errors", "errors.kind.wrong_class", "Digit3", ERRORS, "ui.hotkeys.errors_kind", { kind: "ui.evaluate.errors.kind.wrong_class" }),
  scoped("errors", "errors.kind.poor_fit", "Digit4", ERRORS, "ui.hotkeys.errors_kind", { kind: "ui.evaluate.errors.kind.poor_fit" }),
  scoped("errors", "errors.kind.missed", "Digit5", ERRORS, "ui.hotkeys.errors_kind", { kind: "ui.evaluate.errors.kind.missed" }),
  scoped("errors", "errors.hide", "KeyH", ERRORS, "ui.hotkeys.errors_hide"),
  scoped("compare", "compare.swap", "KeyX", "ui.models.compare.title", "ui.models.compare.swap"),
  scoped("batch", "batch.right", "Digit1", "ui.boxbatch.title", "ui.hotkeys.batch_right"),
  scoped("batch", "batch.wrong", "Digit2", "ui.boxbatch.title", "ui.hotkeys.batch_wrong"),
];

/**
 * Give the keys of a shortcut of the catalogue.
 * @param {string} id - the id, for example "label.copy_previous".
 * @returns {{id: string, codes: string[], shift: boolean, label: string}} the keys and the id, to spread into a shortcut.
 */
export function keysOf(id) {
  const { codes, shift, label } = LABEL_KEYS.find((item) => item.id === id);
  return { id, codes, shift, label };
}

/**
 * Write one fixed key of a Label screen.
 * @param {string} id - the name of the key.
 * @param {string} label - what to show as the key.
 * @param {string} text - the translation key of what it does (also names it when Settings refuses a clash).
 * @param {Object} [keys] - `codes` (`event.code`), `shift` (true, false or null for either), `mod`, `chars` (typed characters that also count).
 * @returns {Object} the entry.
 */
function fixed(id, label, text, { codes = [], shift = false, mod = false, chars = [] } = {}) {
  return { id, codes, shift, mod, chars, label, text };
}

const DIGITS = [1, 2, 3, 4, 5, 6, 7, 8, 9].flatMap((n) => [`Digit${n}`, `Numpad${n}`]);
const LETTERS = Array.from({ length: 26 }, (_, i) => `Key${String.fromCharCode(65 + i)}`);
const ARROWS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"];

/** Label: the keys the screens use that cannot be remapped. */
const LABEL_PAGE_KEYS = [
  fixed("label.pick", "1–9", "ui.label.keys.pick", { codes: DIGITS }),
  fixed("label.recent", "Shift + 1–9", "ui.label.keys.recent", { codes: DIGITS, shift: true }),
  fixed("label.none", "Shift + 0", "ui.label.keys.none", { codes: ["Digit0", "Numpad0"], shift: true }),
  fixed("label.previous", "←", "ui.label.keys.previous", { codes: ["ArrowLeft"] }),
  fixed("label.next", "→", "ui.label.keys.next", { codes: ["ArrowRight"] }),
  fixed("label.first", "Home", "ui.label.keys.first", { codes: ["Home"] }),
  fixed("label.last", "End", "ui.label.keys.last", { codes: ["End"] }),
  // after the candidates of click-to-segment and the points of a selected polygon, which take them first
  fixed("label.frame", ", / .", "ui.label.keys.frame", { codes: ["Comma", "Period"] }),
  fixed("label.clear", "Backspace / Delete", "ui.label.keys.clear", { codes: ["Backspace", "Delete"] }),
  fixed("label.undo", "Ctrl / ⌘ + Z", "ui.label.keys.undo", { codes: ["KeyZ"], mod: true }),
  fixed("label.search", "/", "ui.label.keys.search", { codes: ["Slash"], chars: ["/"] }),
  fixed("label.zoom_in", "+", "ui.label.keys.zoom_in", { codes: ["Equal", "NumpadAdd"], shift: null, chars: ["+", "="] }),
  fixed("label.zoom_out", "−", "ui.label.keys.zoom_out", { codes: ["Minus", "NumpadSubtract"], shift: null, chars: ["-", "_"] }),
  fixed("label.fit", "0", "ui.label.keys.fit", { codes: ["Digit0", "Numpad0"] }),
  // Any letter starts the class search on classification Label, so Settings refuses a single letter (with or without Shift).
  fixed("label.type", "A–Z", "ui.label.keys.type_letters", { codes: LETTERS, shift: null }),
  fixed("label.accept", "A", "ui.label.keys.accept", { codes: ["KeyA"] }),
  fixed("label.reject", "X", "ui.review.keys.reject", { codes: ["KeyX"] }),
  fixed("label.undo_answer", "U", "ui.review.keys.undo", { codes: ["KeyU"] }),
  fixed("label.accept_likely", "Shift + A", "ui.label.keys.accept_likely", { codes: ["KeyA"], shift: true }),
  fixed("label.newer", "Shift + N", "ui.review.keys.newer", { codes: ["KeyN"], shift: true }),
  fixed("label.open_review", "Shift + R", "ui.review.keys.open", { codes: ["KeyR"], shift: true }),
  fixed("label.where", "M", "ui.anomaly.where.key", { codes: ["KeyM"] }),
  fixed("label.region", "D", "ui.anomaly.region.key", { codes: ["KeyD"] }),
  fixed("label.confirm", "C", "ui.label.keys.confirm", { codes: ["KeyC"] }),
  fixed("label.flag", "Shift + M", "ui.label.keys.flag", { codes: ["KeyM"], shift: true }),
  fixed("label.note", "Shift + T", "ui.notes.key", { codes: ["KeyT"], shift: true }),
  fixed("box.fit", "0", "ui.label.keys.fit", { codes: ["Digit0", "Numpad0"] }),
  fixed("box.full", "F", "ui.label.keys.full", { codes: ["KeyF"] }),
  fixed("box.sam", "S", "ui.sam.keys.tool", { codes: ["KeyS"] }),
  fixed("box.candidates", ", / .", "ui.sam.keys.candidates", { codes: ["Comma", "Period"] }),
  fixed("box.sam_remove_last", "Backspace", "ui.sam.keys.remove_last", { codes: ["Backspace"], shift: null }),
  fixed("box.draw_remove_last", "Backspace", "ui.shapes.keys.remove_last", { codes: ["Backspace"], shift: null }),
  fixed("box.brush", "R", "ui.brush.keys.brush", { codes: ["KeyR"] }),
  // W: no other Label action uses it, so Compare works while a suggestion is selected (E corrects it) and
  // beside the eraser (E) of a segmentation type
  fixed("box.errors", "W", "ui.boxes.keys.errors", { codes: ["KeyW"] }),
  fixed("box.eraser", "E", "ui.brush.keys.eraser", { codes: ["KeyE"] }),
  fixed("box.brush_size", "[ / ]", "ui.brush.keys.size", { codes: ["BracketLeft", "BracketRight"], shift: null, chars: ["[", "]", "{", "}"] }),
  fixed("box.holes", "Shift + F", "ui.brush.keys.holes", { codes: ["KeyF"], shift: true }),
  fixed("box.move", "← ↑ → ↓", "ui.brush.keys.move", { codes: ARROWS, shift: null }),
  fixed("box.fix_eraser", "Shift + E", "ui.maskreview.keys.fix_eraser", { codes: ["KeyE"], shift: true }),
  fixed("box.undo_stroke", "Ctrl / ⌘ + Z", "ui.maskreview.keys.fix_undo", { codes: ["KeyZ"], mod: true }),
  fixed("box.polygon", "P", "ui.shapes.keys.polygon", { codes: ["KeyP"] }),
  fixed("box.mode", "M", "ui.shapes.keys.mode", { codes: ["KeyM"] }),
  fixed("box.points", ", / .", "ui.shapes.keys.points", { codes: ["Comma", "Period"] }),
  fixed("box.merge", "J", "ui.shapes.keys.merge", { codes: ["KeyJ"] }),
  fixed("box.split", "Shift + J", "ui.shapes.keys.split", { codes: ["KeyJ"], shift: true }),
  fixed("box.box", "B", "ui.boxes.keys.box", { codes: ["KeyB"] }),
  fixed("box.select", "V", "ui.boxes.keys.select", { codes: ["KeyV"] }),
  fixed("box.hide", "H", "ui.boxes.keys.hide_all", { codes: ["KeyH"] }),
  fixed("box.class", "1–9", "ui.boxes.keys.class", { codes: DIGITS }),
  fixed("box.accept_all", "Shift + A", "ui.boxes.keys.review_accept_all", { codes: ["KeyA"], shift: true }),
  // by the character typed, as the brush size: on a Brazilian keyboard `[` is on the key of the US `]`
  fixed("box.threshold_less", "[", "ui.boxes.keys.threshold", { codes: ["BracketLeft"], chars: ["["] }),
  fixed("box.threshold_more", "]", "ui.boxes.keys.threshold_more", { codes: ["BracketRight"], chars: ["]"] }),
  fixed("box.correct", "E", "ui.boxes.keys.review_correct", { codes: ["KeyE"], shift: null }),
  fixed("box.reject", "X", "ui.boxes.keys.review_reject", { codes: ["KeyX"], shift: null }),
  fixed("box.nudge", "← ↑ → ↓", "ui.boxes.keys.nudge", { codes: ARROWS, shift: null }),
  fixed("box.resize", "Ctrl / ⌘ + ← ↑ → ↓", "ui.boxes.keys.resize", { codes: ARROWS, shift: null, mod: true }),
  fixed("box.delete", "Delete", "ui.boxes.keys.delete", { codes: ["Delete", "Backspace"] }),
  fixed("box.select_all", "Ctrl / ⌘ + A", "ui.boxes.keys.select_all", { codes: ["KeyA"], mod: true }),
  fixed("box.redo", "Ctrl / ⌘ + Shift + Z", "ui.boxes.keys.redo", { codes: ["KeyZ"], shift: true, mod: true }),
  fixed("box.redo_y", "Ctrl / ⌘ + Y", "ui.boxes.keys.redo", { codes: ["KeyY"], shift: null, mod: true }),
  fixed("box.fill", "O", "ui.boxes.keys.fill", { codes: ["KeyO"] }),
  fixed("box.not_here", "N", "ui.boxes.keys.not_here", { codes: ["KeyN"] }),
  fixed("box.type", "T", "ui.boxes.keys.type", { codes: ["KeyT"] }),
  fixed("box.flag_occluded", "Shift + 1", "ui.boxes.keys.flag_occluded", { codes: ["Digit1"], shift: true }),
  fixed("box.flag_truncated", "Shift + 2", "ui.boxes.keys.flag_truncated", { codes: ["Digit2"], shift: true }),
  fixed("box.flag_difficult", "Shift + 3", "ui.boxes.keys.flag_difficult", { codes: ["Digit3"], shift: true }),
];

/** The caps of the keys that confirm, leave a field or move the focus: no page remaps them. */
export const KEY_CAPS = Object.freeze({ enter: "Enter", tab: "Tab", escape: "Esc", complete: "Ctrl / ⌘ + Enter" });

/**
 * Find a fixed key of a Label screen.
 * @param {string} id - the name of the key, for example "box.sam".
 * @returns {Object} the entry.
 * @throws {Error} when there is no such key.
 */
function pageEntry(id) {
  const entry = LABEL_PAGE_KEYS.find((item) => item.id === id);
  if (entry === undefined) {
    throw new Error(`unknown page key ${id}`);
  }
  return entry;
}

/**
 * Tell whether a key press is a fixed key of a Label screen (the physical key, or the typed character for the keys
 * that have `chars`: those are found by the character on every layout, and their `codes` only serve the conflict check).
 * @param {string} id - the name of the key.
 * @param {KeyboardEvent} event - the key press.
 * @returns {boolean} true when the press is that key (Ctrl and Command are checked by the shortcut itself).
 */
export function keyIs(id, event) {
  const { codes, shift, chars } = pageEntry(id);
  if (shift !== null && shift !== event.shiftKey) {
    return false;
  }
  return chars.length > 0 ? chars.includes(event.key) : codes.includes(event.code);
}

/**
 * Give the keys of a fixed key of a Label screen for a shortcut that has no other condition.
 * @param {string} id - the name of the key.
 * @returns {{match: Function, mod: boolean, label: string}} to spread into the shortcut.
 */
export function pageKey(id) {
  return keyMatch(id, () => true);
}

/**
 * Give the keys of a fixed key of a Label screen for a shortcut that also depends on the state of the screen.
 * @param {string} id - the name of the key.
 * @param {Function} when - gets the key press and says whether the shortcut applies now.
 * @returns {{match: Function, mod: boolean, label: string}} to spread into the shortcut.
 */
export function keyMatch(id, when) {
  const { mod, label } = pageEntry(id);
  return { match: (event) => keyIs(id, event) && when(event), mod, label };
}

/**
 * Find the fixed key of a Label screen that a key would clash with.
 * @param {string} code - the `event.code` a command would take.
 * @param {boolean} shift - whether the command needs Shift.
 * @param {boolean} mod - whether the command needs Ctrl or Command.
 * @param {boolean} [single] - whether the command fires on one key press; the second key of a sequence ("g d") never
 *   starts the class search, so the letters of `label.type` only clash with a single key.
 * @returns {{id: string, ids: string[], title: string}|null} the keys in the way (`id`: the first) and the names of
 *   what they do, joined (a digit labels on one screen and sets a flag on another), or null when the key is free.
 */
export function findPageKey(code, shift, mod, single = true) {
  const hits = LABEL_PAGE_KEYS.filter((item) => (single || item.id !== "label.type") && item.mod === mod && item.codes.includes(code) && (item.shift === null || item.shift === shift));
  return hits.length === 0 ? null : { id: hits[0].id, ids: hits.map((item) => item.id), title: [...new Set(hits.map((item) => t(item.text)))].join(" / ") };
}
