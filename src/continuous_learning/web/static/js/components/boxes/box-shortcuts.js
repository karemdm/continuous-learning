/**
 * The keyboard of the box Label screen: the shortcuts of the screen, of the polygon, the brush and click-to-segment tools, and the held keys (Space pans, H hides).
 * @module components/boxes/box-shortcuts
 */

import { formatNumber } from "../../shell/format.js";
import { isTypingTarget, registerScopedHotkeys } from "../../shell/hotkeys.js";
import { t } from "../../shell/i18n.js";
import { KEY_CAPS, keyIs, keyMatch, pageKey } from "../../shell/key-catalog.js";
import { enterAction } from "./box-keys.js";
import { isFull, toggleFull } from "../label/label-fullscreen.js";
import { confirmCheck, isChecking } from "../label/label-check.js";
import { flagKey } from "../label/label-flags.js";
import { noteKey } from "../label/label-notes.js";
import { FLAG_NAMES } from "../object-flags.js";
import { answerSuggestion, deleteSelection } from "./box-answers.js";
import { copyKey } from "./box-copy.js";
import { copyPickKey } from "./box-copy-pick.js";
import { toggleAbsent, toggleComplete, travel } from "./box-marks.js";
import { chooseClass, cycleFill, nextType, setTool, visible } from "./box-nav.js";
import { announce } from "./box-paint.js";
import { trackKeys } from "./box-track-panel.js";

const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const BIG_STEP = 10;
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
 * Tell whether Tab should walk to another suggestion or box: only with the focus on the image, and not at the last
 * one (Tab) or the first one (Shift+Tab), where the key keeps its normal job and moves the focus on, so the image is
 * no keyboard trap (WCAG 2.1.2). From the page itself Tab goes to the next control, as everywhere else.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {KeyboardEvent} event - the key.
 * @returns {boolean} true when there is one more to walk to.
 */
function canWalk(s, event) {
  const step = event.shiftKey ? -1 : 1;
  const list = s.review.count() > 0 ? s.review : s.editor;
  return s.canvas.element.contains(event.target) && !list.atEdge(step);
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
 * Esc: stop the correction, else a drag in progress, else deselect, else close Draw mode, else leave full screen, else take the Select tool.
 * @param {Object} s - the state of the screen (`createState`).
 */
function escapeKey(s) {
  if (s.review.editing()) {
    s.review.setEditing(false);
  } else if (!s.editor.cancel()) {
    if (s.editor.selectedIds().length > 0) {
      s.editor.select(null);
    } else if (s.draw.isOpen()) {
      s.draw.close();
    } else if (isFull()) {
      toggleFull();
    } else {
      setTool(s, "select");
    }
  }
}

/**
 * Tell whether a key is a plain Enter that the screen may take (a focused button, link or summary keeps its own).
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
  return enterAction({ suggestion: s.review.active(), boxSelected: s.editor.selectedIds().length > 0, tool: s.editor.tool() });
}

/**
 * The keys that act on the polygon being drawn or on the picked vertex; they come first, so Enter closes the
 * polygon and Backspace removes its last vertex before their other meanings.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
export function drawingKeys(s) {
  return [
    { match: (event) => isEnter(event) && !event.shiftKey && s.editor.drawing(), label: KEY_CAPS.enter, description: () => t("ui.shapes.keys.close"), handler: () => s.editor.closeDraft() },
    { ...keyMatch("box.draw_remove_last", () => s.editor.drawing()), description: () => t("ui.shapes.keys.remove_last"), handler: () => s.editor.removeLastPoint() },
    { match: (event) => isEnter(event) && !event.shiftKey && !s.editor.drawing() && s.editor.pickedPoints() === 1 && !s.review.active(), label: KEY_CAPS.enter, description: () => t("ui.shapes.keys.insert"), handler: () => insertPoint(s) },
  ];
}

/**
 * The keys of click-to-segment; they come first, so Enter accepts, Backspace removes the last prompt
 * and `,` and `.` walk the candidates while it is the tool.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
export function segmentKeys(s) {
  const sam = s.editor.sam;
  return [
    { ...pageKey("box.sam"), group: "tools", description: () => t("ui.sam.keys.tool"),
      handler: () => setTool(s, "segment") },
    { match: (event) => isEnter(event) && !event.shiftKey && sam.hasCandidates() && !isTypingTarget(event.target), label: KEY_CAPS.enter, description: () => t("ui.sam.keys.accept"), handler: () => sam.accept() },
    { ...keyMatch("box.sam_remove_last", () => sam.busy()), description: () => t("ui.sam.keys.remove_last"), handler: () => sam.removeLast() },
    { ...keyMatch("box.candidates", () => sam.active() && sam.hasCandidates()), description: () => t("ui.sam.keys.candidates"), handler: (event) => sam.walk(event.code === "Period" ? 1 : -1) },
    // the mouse ways of click-to-segment, listed so the keys dialog tells the whole tool
    { match: () => false, group: "tools", label: "Alt + click / Right click", description: () => t("ui.sam.keys.negative"), handler: listedOnly },
    { match: () => false, group: "tools", label: "Drag", description: () => t("ui.sam.keys.box"), handler: listedOnly },
  ];
}

/**
 * The keys of the brush and the eraser; they come first, so `[` and `]` size the brush and Enter and
 * the arrows drive the keyboard pen while one of them is the tool.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
export function brushKeys(s) {
  const brush = s.editor.brush;
  return [
    { ...pageKey("box.brush"), group: "tools", description: () => t("ui.brush.keys.brush"),
      handler: () => setTool(s, "brush") },
    { ...keyMatch("box.eraser", () => !s.review.active()), group: "tools",
      description: () => t("ui.brush.keys.eraser"), handler: () => setTool(s, s.editor.tool() === "eraser" ? "brush" : "eraser") },
    // by the character typed: on a Brazilian keyboard `[` and `]` are not where the US keys are
    { ...keyMatch("box.brush_size", () => brush.active()), description: () => t("ui.brush.keys.size"), handler: (event) => brush.resize(event.key === "]" || event.key === "}", event.shiftKey) },
    { ...pageKey("box.holes"), description: () => t("ui.brush.keys.holes"), handler: () => brush.fillHoles() },
    { match: (event) => isEnter(event) && !event.shiftKey && brush.active() && onImage(s, event.target), label: KEY_CAPS.enter, description: () => t("ui.brush.keys.pen"), handler: () => brush.penToggle() },
    { ...keyMatch("box.move", (event) => !event.ctrlKey && brush.active() && onImage(s, event.target)), description: () => t("ui.brush.keys.move"), handler: (event) => movePen(s, event) },
  ];
}

/**
 * The keys of the brush on a suggested mask or region while it is corrected: R brush, Shift + E eraser,
 * `[` and `]` the size and Ctrl+Z one stroke back. They only answer while Correct is on, so the keys of the mask tools
 * keep their meaning the rest of the time.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
function fixKeys(s) {
  return [
    { ...keyMatch("box.brush", () => fixing(s)), description: () => t("ui.maskreview.keys.fix_brush"), handler: () => s.review.brush().setTool("brush") },
    { ...keyMatch("box.fix_eraser", () => fixing(s)), description: () => t("ui.maskreview.keys.fix_eraser"), handler: () => s.review.brush().setTool("eraser") },
    { ...keyMatch("box.brush_size", () => fixing(s)), description: () => t("ui.maskreview.keys.fix_size"), handler: (event) => s.review.brush().resize(event.key === "]" || event.key === "}", event.shiftKey) },
    { ...keyMatch("box.undo_stroke", () => fixing(s) && s.review.brush().touched()), description: () => t("ui.maskreview.keys.fix_undo"), handler: () => s.review.brush().undoStroke() },
  ];
}

/**
 * The keys of the polygon tool: P picks the tool, M switches between adding and cutting a hole,
 * `,` and `.` walk the vertices of the selected polygon (then the arrows move the vertex and Delete removes it), J
 * merges the selected shapes of one class into one mask and Shift+J splits the selected mask into its pieces.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
export function polygonKeys(s) {
  return [
    { ...pageKey("box.polygon"), group: "tools", description: () => t("ui.shapes.keys.polygon"),
      handler: () => setTool(s, "polygon") },
    { ...pageKey("box.mode"), description: () => t("ui.shapes.keys.mode"), handler: () => toggleMode(s) },
    { ...keyMatch("box.points", () => s.editor.selectedIds().length === 1 && s.editor.selected()?.kind === "polygon"), description: () => t("ui.shapes.keys.points"), handler: (event) => walkPoint(s, event) },
    { ...pageKey("box.merge"), description: () => t("ui.shapes.keys.merge"), handler: () => s.editor.merge() },
    { ...pageKey("box.split"), description: () => t("ui.shapes.keys.split"), handler: () => s.editor.split() },
  ];
}

/**
 * The ways to select several boxes: Shift or Ctrl and a click, Shift and a drag on empty space (both listed only: the
 * pointer of the editor does them) and Ctrl+A, every box of the image (not while typing: the field keeps its own Ctrl+A).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object[]} the shortcuts.
 */
function selectionKeys(s) {
  return [
    { match: () => false, label: "Shift / Ctrl", description: () => s.say("ui.boxes.keys.pick_more"), handler: listedOnly },
    { match: () => false, label: "Shift", description: () => s.say("ui.boxes.keys.pick_area"), handler: listedOnly },
    { ...pageKey("box.select_all"), description: () => s.say("ui.boxes.keys.select_all"), handler: () => s.editor.selectAll() },
  ];
}

/**
 * Tell whether the keyboard focus is on the image or nowhere in particular (Tab then walks the boxes).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {EventTarget} target - where the key was pressed.
 * @returns {boolean} true on the canvas or the page body.
 */
function onImage(s, target) {
  return target === document.body || s.canvas.element.contains(target);
}

/**
 * Tell whether a suggested mask or region is being corrected.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {boolean} true while Correct is on and a suggestion is selected.
 */
function fixing(s) {
  return s.review.editing() && s.review.active();
}

/**
 * Put shortcuts in a group of the shortcuts list (`shortcuts-dialog.js`); one that names its own group
 * keeps it.
 * @param {string} group - the group.
 * @param {Object[]} list - the shortcuts.
 * @returns {Object[]} the shortcuts, each with its group.
 */
function inGroup(group, list) {
  return list.map((item) => ({ group, ...item }));
}

/**
 * Register the shortcuts of the screen (the more specific ones of a segmentation type come first), each in
 * its group of the shortcuts list.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function registerKeys(s) {
  const shapes = s.shaped ? "shapes" : "boxes";
  registerScopedHotkeys(
    [
      ...(s.shaped ? inGroup("suggestions", fixKeys(s)) : []),
      ...(s.shaped ? [...inGroup("segment", segmentKeys(s)), ...inGroup("brush", brushKeys(s))] : []),
      ...(s.shaped ? inGroup(shapes, drawingKeys(s)) : []),
      ...inGroup("suggestions", [
        { ...keyMatch("box.accept_all", () => s.review.count() > 0), description: () => s.say("ui.boxes.keys.review_accept_all"), handler: () => s.threshold.askAcceptAll() },
        { ...pageKey("box.threshold_less"), description: () => s.say("ui.boxes.keys.threshold"), handler: () => s.threshold.step(-1) },
        { ...pageKey("box.threshold_more"), description: () => s.say("ui.boxes.keys.threshold_more"), handler: () => s.threshold.step(1) },
        { match: (event) => s.review.active() && (keyIs("label.accept", event) || (isEnter(event) && !event.shiftKey && enter(s) === "accept")), label: "A / Enter", description: () => s.say("ui.boxes.keys.review_accept"), handler: () => answerSuggestion(s, false) },
        { ...keyMatch("box.correct", () => s.review.active()), description: () => s.say("ui.boxes.keys.review_correct"), handler: () => s.review.setEditing(!s.review.editing()) },
        { ...keyMatch("box.reject", () => s.review.active()), description: () => s.say("ui.boxes.keys.review_reject"), handler: () => answerSuggestion(s, true) },
      ]),
      ...inGroup("tools", [
        { ...pageKey("box.select"), description: () => s.say("ui.boxes.keys.select"), handler: () => setTool(s, "select") },
      ]),
      ...(s.shaped ? inGroup(shapes, polygonKeys(s)) : inGroup("tools", [{ ...pageKey("box.box"), description: () => s.say("ui.boxes.keys.box"), handler: () => setTool(s, "box") }])),
      // the behaviour of H (tap to hide or show every shape, hold to peek) is in the key listeners below; this row only lists it
      ...inGroup("view", [
        { ...pageKey("box.hide"), description: () => s.say("ui.boxes.keys.hide_all"), handler: listedOnly },
      ]),
      ...inGroup("classes", [
        { ...pageKey("box.class"), description: () => s.say("ui.boxes.keys.class"), handler: (event) => pickClassKey(s, event) },
        { ...pageKey("label.search"), description: () => t("ui.label.keys.search"), handler: () => s.picker.focusSearch() },
      ]),
      ...inGroup(shapes, [
        { match: (event) => isEnter(event) && !event.shiftKey && enter(s) === "add", label: KEY_CAPS.enter, description: () => s.say("ui.boxes.keys.add"), handler: () => s.editor.addAtCentre(visible(s)) },
        { ...keyMatch("box.nudge", (event) => !event.ctrlKey && (s.editor.selectedIds().length > 0 || s.review.editing())), description: () => s.say("ui.boxes.keys.nudge"), handler: (event) => nudgeKey(s, event) },
        ...(s.shaped ? [] : [{ ...keyMatch("box.resize", () => !s.shaped && (s.editor.selected() !== null || s.review.editing())), description: () => s.say("ui.boxes.keys.resize"), handler: (event) => resizeKey(s, event) }]),
      ]),
      ...inGroup("images", [
        { ...pageKey("label.previous"), description: () => t("ui.label.keys.previous"), handler: () => s.queue.move(-1) },
        { ...pageKey("label.next"), description: () => t("ui.label.keys.next"), handler: () => s.queue.move(1) },
        { ...pageKey("label.first"), description: () => t("ui.label.keys.first"), handler: () => s.queue.goTo(0) },
        { ...pageKey("label.last"), description: () => t("ui.label.keys.last"), handler: () => s.queue.goTo(Infinity) },
        { ...keyMatch("label.frame", () => s.frames.active()), description: () => t("ui.label.keys.frame"), handler: (event) => s.frames.step(event.code === "Period" ? 1 : -1) },
      ]),
      ...inGroup(shapes, [
        { match: (event) => event.code === "Tab" && canWalk(s, event), label: KEY_CAPS.tab, description: () => s.say("ui.boxes.keys.walk"), handler: (event) => walkKey(s, event) },
        { ...pageKey("box.delete"), description: () => s.say("ui.boxes.keys.delete"), handler: () => deleteSelection(s) },
        ...selectionKeys(s),
      ]),
      ...inGroup("general", [
        { ...pageKey("label.undo"), description: () => t("ui.label.keys.undo"), handler: () => travel(s, true) },
        { ...pageKey("box.redo"), description: () => s.say("ui.boxes.keys.redo"), handler: () => travel(s, false) },
        { ...pageKey("box.redo_y"), description: () => s.say("ui.boxes.keys.redo"), handler: () => travel(s, false) },
        { codes: ["Escape"], label: KEY_CAPS.escape, description: () => s.say("ui.boxes.keys.escape"), handler: () => escapeKey(s) },
      ]),
      ...inGroup("images", [
        { ...keyMatch("label.confirm", () => isChecking(s)), description: () => s.say("ui.boxes.keys.confirm"), handler: () => confirmCheck(s) },
        copyKey(s),
        copyPickKey(s),
        flagKey(s),
        noteKey(s),
      ]),
      ...inGroup(shapes, FLAG_NAMES.map((name) => flagToggle(s, name))),
      ...inGroup("tracks", trackKeys(s)),
      ...inGroup("view", [
        { ...pageKey("box.fill"), description: () => s.say("ui.boxes.keys.fill"), handler: () => cycleFill(s) },
      ]),
      ...inGroup("suggestions", [
        { ...keyMatch("label.newer", () => s.reviewFilter.newer() !== null), description: () => t("ui.review.keys.newer"), handler: () => s.reviewFilter.show() },
      ]),
      ...inGroup("classes", [
        { ...pageKey("box.not_here"), description: () => s.say("ui.boxes.keys.not_here"), handler: () => toggleAbsent(s, s.currentId) },
      ]),
      ...inGroup("images", [
        { match: (event) => event.code === "Enter" || event.code === "NumpadEnter", mod: true, label: KEY_CAPS.complete, description: () => s.say("ui.boxes.keys.complete"), handler: () => toggleComplete(s, true) },
        { ...pageKey("box.type"), when: () => (s.project.typeList ?? []).length > 1, description: () => s.say("ui.boxes.keys.type"),
          handler: () => nextType(s) },
      ]),
      ...inGroup("view", [
        { ...pageKey("label.zoom_in"), description: () => t("ui.label.keys.zoom_in"), handler: () => s.canvas.zoomBy(1) },
        { ...pageKey("label.zoom_out"), description: () => t("ui.label.keys.zoom_out"), handler: () => s.canvas.zoomBy(-1) },
        { ...pageKey("box.fit"), description: () => t("ui.label.keys.fit"), handler: () => s.canvas.fit() },
        // W (Compare with the model) is handled by the key listeners below; this row only lists it
        { ...pageKey("box.errors"), when: () => !s.errorLayer.button.hidden, description: () => s.say("ui.boxes.keys.errors"),
          handler: listedOnly },
        { ...pageKey("box.full"), description: () => t("ui.label.keys.full"), handler: () => toggleFull() },
        { match: () => false, label: "Space", description: () => t("ui.label.keys.pan"), handler: listedOnly },
      ]),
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
 * @param {string} name - the flag (`FLAG_NAMES`; its keys are `box.flag_<name>` in the key catalog).
 * @returns {Object} the shortcut.
 */
function flagToggle(s, name) {
  return { ...pageKey(`box.flag_${name}`), description: () => s.say(`ui.boxes.keys.flag_${name}`), handler: () => toggleFlag(s, name) };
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
  } else if (keyIs("box.errors", event) && !event.repeat && !s.errorLayer.button.hidden) {
    s.errorLayer.toggle();
  } else if (keyIs("box.hide", event) && !event.repeat) {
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
  } else if (keyIs("box.hide", event) && s.hideKey !== null) {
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
function blurHeld(s) {
  if (s.hideKey !== null) {
    s.shapes.setAllHidden(s.hideKey.was);
    s.hideKey = null;
  }
}

/**
 * Stop the warm worker of click-to-segment (the view closes or the page goes away).
 * @param {Object} s - the state of the screen (`createState`).
 */
function closeSegment(s) {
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
