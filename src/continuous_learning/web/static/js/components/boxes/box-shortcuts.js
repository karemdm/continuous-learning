/**
 * The keyboard of the box Label screen: the shortcuts of the screen, of the polygon, the brush and click-to-segment tools, and the held keys (Space pans, H hides).
 * @module components/boxes/box-shortcuts
 */

import { formatNumber } from "../../shell/format.js";
import { isTypingTarget, registerScopedHotkeys } from "../../shell/hotkeys.js";
import { t } from "../../shell/i18n.js";
import { enterAction } from "../box-keys.js";
import { confirmCheck, isChecking } from "../label-check.js";
import { flagKey } from "../label-flags.js";
import { FLAG_NAMES } from "../object-flags.js";
import { answerSuggestion, deleteSelection } from "./box-answers.js";
import { copyKey } from "./box-copy.js";
import { copyPickKey } from "./box-copy-pick.js";
import { toggleAbsent, toggleComplete, travel } from "./box-marks.js";
import { chooseClass, cycleFill, nextType, setTool, visible } from "./box-nav.js";
import { announce } from "./box-paint.js";

const DIGIT = /^(Digit|Numpad)([1-9])$/;
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const BIG_STEP = 10;
/** The characters that size the brush (`{` and `}` are the same keys with Shift on a US keyboard). */
const BRACKETS = new Set(["[", "]", "{", "}"]);
const HOLD_MS = 350;  // H held longer than this only peeks; a shorter tap toggles

/**
 * Insert a vertex in the selected polygon (Enter, while a vertex is picked).
 * @param {Object} s - the state of the screen (`createState`).
 */
function insertPoint(s) {
  if (s.editor.insertPoint()) {
    announce(s, t("ui.shapes.done.point"));
  }
}

/**
 * Move the keyboard pen of the brush (the arrows, a quarter of the brush; Shift: four times that).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 */
function movePen(s, event) {
  const brush = s.editor.brush;
  const [dx, dy] = ARROWS[event.code];
  const step = Math.max(1, Math.round(brush.size() / 4)) * (event.shiftKey ? 4 : 1);
  brush.penMove(dx * step, dy * step);
}

/**
 * Switch between adding and cutting a hole (M); another tool on takes the polygon tool.
 * @param {Object} s - the state of the screen (`createState`).
 */
function toggleMode(s) {
  if (s.editor.tool() !== "polygon") {
    setTool(s, "polygon");
  }
  announce(s, t(`ui.shapes.mode.${s.editor.toggleMode()}_on`));
}

/**
 * Walk the vertices of the selected polygon (`,` and `.`).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 */
function walkPoint(s, event) {
  const at = s.editor.walkPoint(event.code === "Period" ? 1 : -1);
  if (at) {
    announce(s, t("ui.shapes.point", { index: formatNumber(at.index), total: formatNumber(at.total) }));
  }
}

/**
 * Do nothing: the behaviour of H is in the held-key listeners, and its row only lists it.
 */
function listedOnly() {
  return undefined;
}

/**
 * Give the class of a digit key to the suggestion being corrected, or choose it.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 */
function pickClassKey(s, event) {
  const item = s.classes[Number(event.code.slice(-1)) - 1];
  if (!item) {
    return;
  }
  if (s.review.editing()) {
    s.review.setClass(item.id);
  } else {
    chooseClass(s, item);
  }
}

/**
 * Move the selected box, or the suggestion being corrected, with the arrows (Shift: 10 px).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 */
function nudgeKey(s, event) {
  const [dx, dy] = ARROWS[event.code];
  const step = event.shiftKey ? BIG_STEP : 1;
  if (s.review.editing()) {
    s.review.nudge(dx * step, dy * step);
  } else {
    s.editor.nudge(dx * step, dy * step);
  }
}

/**
 * Resize the selected box, or the suggestion being corrected, with Ctrl and the arrows (Shift: 10 px).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 */
function resizeKey(s, event) {
  const [dx, dy] = ARROWS[event.code];
  const step = event.shiftKey ? BIG_STEP : 1;
  if (s.review.editing()) {
    s.review.resizeBy(dx * step, dy * step);
  } else {
    s.editor.resizeBy(dx * step, dy * step);
  }
}

/**
 * Walk the suggestions, or else the boxes (Tab and Shift+Tab), and say the one reached.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 */
function walkKey(s, event) {
  const step = event.shiftKey ? -1 : 1;
  if (s.review.count() > 0) {
    s.review.walk(step);
    return;
  }
  const box = s.editor.walk(step);
  if (box) {
    announce(s, s.editor.describe(box));
  }
}

/**
 * Esc: stop the correction, else a drag in progress, else deselect, else close Draw mode, else take the Select tool.
 * @param {Object} s - the state of the screen (`createState`).
 */
function escapeKey(s) {
  if (s.review.editing()) {
    s.review.setEditing(false);
  } else if (!s.editor.cancel()) {
    if (s.editor.selected()) {
      s.editor.select(null);
    } else if (s.draw.isOpen()) {
      s.draw.close();
    } else {
      setTool(s, "select");
    }
  }
}

/**
 * Tell whether a key is a plain Enter that the screen may take (a focused button, link or summary keeps its own).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 * @returns {boolean} true for Enter or the Enter of the keypad outside a button.
 */
export function isEnter(event) {
  return ["Enter", "NumpadEnter"].includes(event.code) && !event.target.closest?.("button, a, summary");
}

/**
 * Tell what Enter does now: accept the selected suggestion, add a box (Box tool), or nothing.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {"accept"|"add"|null} the action.
 */
export function enter(s) {
  return enterAction({ suggestion: s.review.active(), boxSelected: s.editor.selected() !== null, tool: s.editor.tool() });
}

/**
 * The keys that act on the polygon being drawn or on the picked vertex; they come first, so Enter closes the
 * polygon and Backspace removes its last vertex before their other meanings (issue #225).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
export function drawingKeys(s) {
  return [
    { match: (event) => isEnter(event) && !event.shiftKey && s.editor.drawing(), label: "Enter", description: () => t("ui.shapes.keys.close"), handler: () => s.editor.closeDraft() },
    { match: (event) => event.code === "Backspace" && s.editor.drawing(), label: "Backspace", description: () => t("ui.shapes.keys.remove_last"), handler: () => s.editor.removeLastPoint() },
    { match: (event) => isEnter(event) && !event.shiftKey && !s.editor.drawing() && s.editor.pickedPoints() === 1 && !s.review.active(), label: "Enter", description: () => t("ui.shapes.keys.insert"), handler: () => insertPoint(s) },
  ];
}

/**
 * The keys of click-to-segment (issue #227); they come first, so Enter accepts, Backspace removes the last prompt
 * and `,` and `.` walk the candidates while it is the tool.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
export function segmentKeys(s) {
  const sam = s.editor.sam;
  return [
    { match: (event) => event.code === "KeyS" && !event.shiftKey, label: "S", description: () => t("ui.sam.keys.tool"), handler: () => setTool(s, "segment") },
    { match: (event) => isEnter(event) && !event.shiftKey && sam.hasCandidates() && !isTypingTarget(event.target), label: "Enter", description: () => t("ui.sam.keys.accept"), handler: () => sam.accept() },
    { match: (event) => event.code === "Backspace" && sam.busy(), label: "Backspace", description: () => t("ui.sam.keys.remove_last"), handler: () => sam.removeLast() },
    { match: (event) => (event.code === "Comma" || event.code === "Period") && !event.shiftKey && sam.active(), label: ", / .", description: () => t("ui.sam.keys.candidates"), handler: (event) => sam.walk(event.code === "Period" ? 1 : -1) },
  ];
}

/**
 * The keys of the brush and the eraser (issue #226); they come first, so `[` and `]` size the brush and Enter and
 * the arrows drive the keyboard pen while one of them is the tool.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
export function brushKeys(s) {
  const brush = s.editor.brush;
  return [
    { codes: ["KeyR"], label: "R", description: () => t("ui.brush.keys.brush"), handler: () => setTool(s, "brush") },
    { match: (event) => event.code === "KeyE" && !event.shiftKey && !s.review.active(), label: "E", description: () => t("ui.brush.keys.eraser"), handler: () => setTool(s, s.editor.tool() === "eraser" ? "brush" : "eraser") },
    // by the character typed: on a Brazilian keyboard `[` and `]` are not where the US keys are
    { match: (event) => BRACKETS.has(event.key) && brush.active(), label: "[ / ]", description: () => t("ui.brush.keys.size"), handler: (event) => brush.resize(event.key === "]" || event.key === "}", event.shiftKey) },
    { match: (event) => event.code === "KeyF" && event.shiftKey, label: "Shift + F", description: () => t("ui.brush.keys.holes"), handler: () => brush.fillHoles() },
    { match: (event) => isEnter(event) && !event.shiftKey && brush.active() && onImage(s, event.target), label: "Enter", description: () => t("ui.brush.keys.pen"), handler: () => brush.penToggle() },
    { match: (event) => event.code in ARROWS && !event.ctrlKey && brush.active() && onImage(s, event.target), label: "← ↑ → ↓", description: () => t("ui.brush.keys.move"), handler: (event) => movePen(s, event) },
  ];
}

/**
 * The keys of the brush on a suggested mask or region while it is corrected (issue #808): R brush, Shift + E eraser,
 * `[` and `]` the size and Ctrl+Z one stroke back. They only answer while Correct is on, so the keys of the mask tools
 * keep their meaning the rest of the time.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
export function fixKeys(s) {
  return [
    { match: (event) => fixing(s) && event.code === "KeyR" && !event.shiftKey, label: "R", description: () => t("ui.maskreview.keys.fix_brush"), handler: () => s.review.brush().setTool("brush") },
    { match: (event) => fixing(s) && event.code === "KeyE" && event.shiftKey, label: "Shift + E", description: () => t("ui.maskreview.keys.fix_eraser"), handler: () => s.review.brush().setTool("eraser") },
    { match: (event) => fixing(s) && BRACKETS.has(event.key), label: "[ / ]", description: () => t("ui.maskreview.keys.fix_size"), handler: (event) => s.review.brush().resize(event.key === "]" || event.key === "}", event.shiftKey) },
    { match: (event) => fixing(s) && event.code === "KeyZ" && !event.shiftKey && s.review.brush().touched(), mod: true, label: "Ctrl / ⌘ + Z", description: () => t("ui.maskreview.keys.fix_undo"), handler: () => s.review.brush().undoStroke() },
  ];
}

/**
 * The keys of the polygon tool (issue #225): P picks the tool, M switches between adding and cutting a hole, and
 * `,` and `.` walk the vertices of the selected polygon (then the arrows move the vertex and Delete removes it).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
export function polygonKeys(s) {
  return [
    { codes: ["KeyP"], label: "P", description: () => t("ui.shapes.keys.polygon"), handler: () => setTool(s, "polygon") },
    { codes: ["KeyM"], label: "M", description: () => t("ui.shapes.keys.mode"), handler: () => toggleMode(s) },
    { match: (event) => (event.code === "Comma" || event.code === "Period") && !event.shiftKey, label: ", / .", description: () => t("ui.shapes.keys.points"), handler: (event) => walkPoint(s, event) },
  ];
}

/**
 * Tell whether the keyboard focus is on the image or nowhere in particular (Tab then walks the boxes).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {EventTarget} target - where the key was pressed.
 * @returns {boolean} true on the canvas or the page body.
 */
export function onImage(s, target) {
  return target === document.body || s.canvas.element.contains(target);
}

/**
 * Tell whether a suggested mask or region is being corrected.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {boolean} true while Correct is on and a suggestion is selected.
 */
export function fixing(s) {
  return s.review.editing() && s.review.active();
}

/**
 * Register the shortcuts of the screen (the more specific ones of a segmentation type come first).
 * @param {Object} s - the state of the screen (`createState`).
 */
export function registerKeys(s) {
  registerScopedHotkeys(
    [
      ...(s.shaped ? fixKeys(s) : []),
      ...(s.shaped ? [...segmentKeys(s), ...brushKeys(s), ...drawingKeys(s)] : []),
      { match: (event) => s.review.acceptable() > 0 && event.shiftKey && event.code === "KeyA", label: "Shift + A", description: () => s.say("ui.boxes.keys.review_accept_all"), handler: () => s.threshold.askAcceptAll() },
      { codes: ["BracketLeft"], label: "[", description: () => s.say("ui.boxes.keys.threshold"), handler: () => s.threshold.step(-1) },
      { codes: ["BracketRight"], label: "]", description: () => s.say("ui.boxes.keys.threshold_more"), handler: () => s.threshold.step(1) },
      { match: (event) => s.review.active() && !event.shiftKey && (event.code === "KeyA" || (isEnter(event) && enter(s) === "accept")), label: "A / Enter", description: () => s.say("ui.boxes.keys.review_accept"), handler: () => answerSuggestion(s, false) },
      { match: (event) => s.review.active() && event.code === "KeyE", label: "E", description: () => s.say("ui.boxes.keys.review_correct"), handler: () => s.review.setEditing(!s.review.editing()) },
      { match: (event) => s.review.active() && event.code === "KeyX", label: "X", description: () => s.say("ui.boxes.keys.review_reject"), handler: () => answerSuggestion(s, true) },
      { codes: ["KeyV"], label: "V", description: () => s.say("ui.boxes.keys.select"), handler: () => setTool(s, "select") },
      ...(s.shaped ? polygonKeys(s) : [{ codes: ["KeyB"], label: "B", description: () => s.say("ui.boxes.keys.box"), handler: () => setTool(s, "box") }]),
      // the behaviour of H (tap to hide or show every shape, hold to peek) is in the key listeners below; this row only lists it
      { codes: ["KeyH"], label: "H", description: () => s.say("ui.boxes.keys.hide_all"), handler: listedOnly },
      { match: (event) => DIGIT.test(event.code) && !event.shiftKey, label: "1–9", description: () => s.say("ui.boxes.keys.class"), handler: (event) => pickClassKey(s, event) },
      { match: (event) => event.key === "/" && !event.shiftKey, label: "/", description: () => t("ui.label.keys.search"), handler: () => s.picker.focusSearch() },
      { match: (event) => isEnter(event) && !event.shiftKey && enter(s) === "add", label: "Enter", description: () => s.say("ui.boxes.keys.add"), handler: () => s.editor.addAtCentre(visible(s)) },
      { match: (event) => event.code in ARROWS && !event.ctrlKey && (s.editor.selected() !== null || s.review.editing()), label: "← ↑ → ↓", description: () => s.say("ui.boxes.keys.nudge"), handler: (event) => nudgeKey(s, event) },
      { match: (event) => !s.shaped && event.code in ARROWS && (s.editor.selected() !== null || s.review.editing()), mod: true, label: "Ctrl / ⌘ + ← ↑ → ↓", description: () => s.say("ui.boxes.keys.resize"), handler: (event) => resizeKey(s, event) },
      { codes: ["ArrowLeft"], label: "←", description: () => t("ui.label.keys.previous"), handler: () => s.queue.move(-1) },
      { codes: ["ArrowRight"], label: "→", description: () => t("ui.label.keys.next"), handler: () => s.queue.move(1) },
      { codes: ["Home"], label: "Home", description: () => t("ui.label.keys.first"), handler: () => s.queue.goTo(0) },
      { codes: ["End"], label: "End", description: () => t("ui.label.keys.last"), handler: () => s.queue.goTo(Infinity) },
      { match: (event) => event.code === "Tab" && onImage(s, event.target), label: "Tab", description: () => s.say("ui.boxes.keys.walk"), handler: (event) => walkKey(s, event) },
      { codes: ["Delete", "Backspace"], label: "Delete", description: () => s.say("ui.boxes.keys.delete"), handler: () => deleteSelection(s) },
      { codes: ["KeyZ"], mod: true, label: "Ctrl / ⌘ + Z", description: () => t("ui.label.keys.undo"), handler: () => travel(s, true) },
      { match: (event) => (event.code === "KeyZ" && event.shiftKey) || event.code === "KeyY", mod: true, label: "Ctrl / ⌘ + Shift + Z", description: () => s.say("ui.boxes.keys.redo"), handler: () => travel(s, false) },
      { codes: ["Escape"], label: "Esc", description: () => s.say("ui.boxes.keys.escape"), handler: () => escapeKey(s) },
      { match: (event) => event.code === "KeyC" && !event.shiftKey && isChecking(s), label: "C", description: () => s.say("ui.boxes.keys.confirm"), handler: () => confirmCheck(s) },
      copyKey(s),
      copyPickKey(s),
      flagKey(s),
      ...FLAG_NAMES.map((name, place) => flagToggle(s, name, place)),
      { codes: ["KeyO"], label: "O", description: () => s.say("ui.boxes.keys.fill"), handler: () => cycleFill(s) },
      { match: (event) => event.code === "KeyN" && event.shiftKey && s.reviewFilter.newer() !== null, label: "Shift + N", description: () => t("ui.review.keys.newer"), handler: () => s.reviewFilter.show() },
      { codes: ["KeyN"], label: "N", description: () => s.say("ui.boxes.keys.not_here"), handler: () => toggleAbsent(s, s.currentId) },
      { match: (event) => event.code === "Enter" || event.code === "NumpadEnter", mod: true, label: "Ctrl / ⌘ + Enter", description: () => s.say("ui.boxes.keys.complete"), handler: () => toggleComplete(s, true) },
      { codes: ["KeyT"], label: "T", description: () => s.say("ui.boxes.keys.type"), handler: () => nextType(s) },
      { match: (event) => event.key === "+" || event.key === "=", label: "+", description: () => t("ui.label.keys.zoom_in"), handler: () => s.canvas.zoomBy(1) },
      { match: (event) => event.key === "-" || event.key === "_", label: "−", description: () => t("ui.label.keys.zoom_out"), handler: () => s.canvas.zoomBy(-1) },
      { codes: ["Digit0", "Numpad0", "KeyF"], label: "0 / F", description: () => t("ui.label.keys.fit"), handler: () => s.canvas.fit() },
    ],
    s.signal,
  );
}

/**
 * Set or clear a flag on the selected box or polygon (a mask has none).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} name - the flag (`FLAG_NAMES`).
 */
function toggleFlag(s, name) {
  const box = s.editor.selected();
  if (box && box.kind !== "mask") {
    s.editor.setFlag(box.id, name, box[name] !== true);
  }
}

/**
 * Shift + 1, 2 and 3 set or clear Occluded, Truncated and Difficult on the selected box or polygon.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} name - the flag (`FLAG_NAMES`).
 * @param {number} place - its place in `FLAG_NAMES`, from 0.
 * @returns {Object} the shortcut.
 */
function flagToggle(s, name, place) {
  const code = `Digit${place + 1}`;
  return { codes: [code], shift: true, label: `Shift + ${place + 1}`, description: () => s.say(`ui.boxes.keys.flag_${name}`), handler: () => toggleFlag(s, name) };
}

/**
 * Space pans while it is down, E shows or hides the errors of the model, and H taps to hide or show every shape.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 */
export function keydownHeld(s, event) {
  if (isTypingTarget(event.target) || event.ctrlKey || event.metaKey || event.altKey || document.querySelector("dialog[open]")) {
    return;
  }
  if (event.code === "Space" && !event.target.closest?.("button, a, summary, [role='option']")) {
    event.preventDefault();
    if (s.toolBeforeSpace === null) {
      s.toolBeforeSpace = s.editor.tool();
      setTool(s, "pan");
    }
  } else if (event.code === "KeyE" && !s.shaped && !event.repeat && !s.review.active() && !s.errorLayer.button.hidden) {
    s.errorLayer.toggle();
  } else if (event.code === "KeyH" && !event.repeat) {
    s.hideKey = { was: s.shapes.allHidden(), at: Date.now() };
    s.shapes.setAllHidden(!s.hideKey.was);
  }
}

/**
 * Give back the tool Space took, and the shapes H hid when it was held past `HOLD_MS`.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 */
export function keyupHeld(s, event) {
  if (event.code === "Space" && s.toolBeforeSpace !== null) {
    setTool(s, s.toolBeforeSpace);
    s.toolBeforeSpace = null;
  } else if (event.code === "KeyH" && s.hideKey !== null) {
    if (Date.now() - s.hideKey.at > HOLD_MS) {
      s.shapes.setAllHidden(s.hideKey.was);
    }
    s.hideKey = null;
  }
}

/**
 * Give back the shapes H hid when the window loses the focus with the key down.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function blurHeld(s) {
  if (s.hideKey !== null) {
    s.shapes.setAllHidden(s.hideKey.was);
    s.hideKey = null;
  }
}

/**
 * Stop the warm worker of click-to-segment (the view closes or the page goes away).
 * @param {Object} s - the state of the screen (`createState`).
 */
export function closeSegment(s) {
  s.editor.sam.close();
}

/**
 * Register the held keys, the warning before the page closes with a change unsaved and the last flush.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function registerHeld(s) {
  const { signal } = s;
  // held keys: Space pans while it is down; H taps to hide or show every shape and, held past HOLD_MS, only peeks
  // (the shapes come back when it is released)
  document.addEventListener("keydown", (event) => keydownHeld(s, event), { signal });
  document.addEventListener("keyup", (event) => keyupHeld(s, event), { signal });
  window.addEventListener("blur", () => blurHeld(s), { signal });
  window.addEventListener("beforeunload", (event) => {
    if (s.session.pending()) {
      s.session.flush();
      event.preventDefault();
    }
  }, { signal });
  signal.addEventListener("abort", () => s.session.flush(), { once: true });
  if (s.shaped) {
    // the warm worker of click-to-segment stops when the view closes or the page goes away
    window.addEventListener("pagehide", () => closeSegment(s), { signal });
    signal.addEventListener("abort", () => closeSegment(s), { once: true });
  }
}
