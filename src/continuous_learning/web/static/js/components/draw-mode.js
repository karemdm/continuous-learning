/**
 * Draw mode of the Label screen of boxes, for a finger (design of issue #202 section 6 and the spec of issue #222):
 * a full-screen state over the page with a top bar (Close, the position, the save state, Peek and "more"), the image
 * in all the room left and a bottom bar of five 44 px slots (Tool, Class, Undo, Complete, Done). It reuses the box
 * editor, the canvas and the session of the screen: this module only owns the bars, the button that enters, the way
 * out (Close, Done, Esc and the back gesture of the browser, one history entry) and the state of the page while it
 * is open. The mode is offered where a finger is the pointer: under 768 px and on a coarse pointer up to 1099 px.
 * @module components/draw-mode
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classSwatch } from "./class-chip.js";
import { createDrawSheet } from "./draw-sheet.js";
import { createPopover } from "./popover.js";

/** Where Draw mode is offered: a phone, or a coarse pointer up to a tablet (a mouse at 768 px and up keeps the page). */
export const DRAW_QUERY = "(max-width: 767px), (pointer: coarse) and (max-width: 1099px)";
const TOOL_CAPTIONS = { select: "ui.label.tool.select_short", box: "ui.label.tool.box_short", polygon: "ui.label.tool.polygon_short", pan: "ui.label.tool.pan_short", brush: "ui.label.tool.brush_short", eraser: "ui.label.tool.eraser_short", segment: "ui.label.tool.segment_short" };
const TOOL_ICONS = { select: "pointer", box: "box", polygon: "polygon", pan: "hand", brush: "brush", eraser: "eraser", segment: "segment" };

/**
 * Make a 44 px button of the bars.
 * @param {string} iconName - the icon.
 * @param {string} className - the classes after `draw-button`.
 * @returns {HTMLButtonElement} the button (the text is set by `refresh`).
 */
function barButton(iconName, className) {
  return el("button", { type: "button", class: `btn draw-button ${className}` }, icon(iconName), el("span", { class: "draw-button-text" }));
}

/**
 * Build the state of the mode: the options, what is open and chosen, and the elements of the two bars.
 * @param {Object} options - how it works (see `createDrawMode`).
 * @returns {Object} the state.
 */
function createState(options) {
  // picker: `{element, home}`, the class picker and the place it lives in
  const s = { ...options, words: options.words ?? t, query: window.matchMedia(DRAW_QUERY), opened: false, tool: "select", current: null, hinted: false, picker: null, selected: false };
  s.closeButton = barButton("close", "btn-ghost draw-close");
  s.position = el("span", { class: "draw-position" });
  s.save = el("span", { class: "draw-save", "aria-hidden": "true" });
  s.peek = barButton("eye", "btn-ghost draw-peek");
  s.morePanel = el("div", { class: "draw-panel draw-more-panel", role: "menu", hidden: true });
  s.moreButton = barButton("more", "btn-ghost draw-more");
  s.moreButton.setAttribute("aria-haspopup", "menu");
  s.moreWrap = el("div", { class: "draw-pop" }, s.moreButton, s.morePanel);
  s.top = el("div", { class: "draw-top" }, s.closeButton, s.position, s.save, s.peek, s.moreWrap);
  s.toolPanel = el("div", { class: "draw-panel draw-tool-panel", role: "menu", hidden: true });
  s.toolButton = barButton("pointer", "btn-secondary draw-tool");
  s.toolButton.setAttribute("aria-haspopup", "menu");
  s.toolWrap = el("div", { class: "draw-pop draw-pop-tool" }, s.toolButton, s.toolPanel);
  s.classPill = el("button", { type: "button", class: "draw-class", "aria-haspopup": "dialog" });
  s.undoButton = barButton("undo", "btn-secondary draw-undo");
  s.completeButton = barButton("check", "btn-secondary draw-complete");
  s.doneButton = barButton("check", "btn-primary draw-done");
  s.bar = el("div", { class: "draw-bar", role: "toolbar" }, s.toolWrap, s.classPill, s.undoButton, s.completeButton, s.doneButton);
  s.classAction = barButton("tag", "btn-secondary draw-action-class");
  s.duplicateAction = barButton("copy", "btn-secondary draw-action-duplicate");
  s.deleteAction = barButton("trash", "btn-secondary btn-danger-outline draw-action-delete");
  s.actions = el("div", { class: "draw-actions", role: "toolbar", hidden: true }, s.classAction, s.duplicateAction, s.deleteAction);
  s.enter = el("button", { type: "button", class: "btn btn-primary draw-enter" }, icon("box"), el("span", { class: "draw-enter-text" }));
  return s;
}

/**
 * Make one tile of the Tool popover.
 * @param {Object} s - the state of the mode.
 * @param {string} id - the tool.
 * @returns {HTMLButtonElement} the tile.
 */
function toolTile(s, id) {
  const tile = el("button", { type: "button", class: "popover-item draw-tile", role: "menuitemradio", "aria-checked": String(id === s.tool), "data-tool": id }, icon(TOOL_ICONS[id]), el("span", { text: t(TOOL_CAPTIONS[id]) }));
  tile.addEventListener("click", () => chooseTool(s, id));
  return tile;
}

/**
 * Close the Tool popover and tell the screen the tool chosen.
 * @param {Object} s - the state of the mode.
 * @param {string} id - the tool.
 */
function chooseTool(s, id) {
  s.toolMenu.close(true);
  s.onTool(id);
}

/**
 * Make one row of the "more" menu.
 * @param {Object} s - the state of the mode.
 * @param {{label: string, icon: string, onSelect: Function, disabled?: boolean}} item - the item.
 * @returns {HTMLButtonElement} the row.
 */
function moreRow(s, item) {
  const row = el("button", { type: "button", class: "popover-item draw-row", role: "menuitem", disabled: item.disabled === true }, icon(item.icon), el("span", { text: item.label }));
  row.addEventListener("click", () => chooseMore(s, item));
  return row;
}

/**
 * Close the "more" menu and run the item chosen.
 * @param {Object} s - the state of the mode.
 * @param {{onSelect: Function}} item - the item.
 */
function chooseMore(s, item) {
  s.moreMenu.close(true);
  item.onSelect();
}

/**
 * Write the texts of the buttons that only have a name.
 * @param {Object} s - the state of the mode.
 */
function refreshButtons(s) {
  const { words } = s;
  s.enter.querySelector(".draw-enter-text").textContent = t("ui.draw.enter");
  s.enter.title = words("ui.draw.enter_hint");
  s.enter.setAttribute("aria-label", words("ui.draw.enter_hint"));
  const names = [[s.closeButton, "ui.draw.close"], [s.peek, "ui.draw.peek"], [s.moreButton, "ui.draw.more"], [s.undoButton, "ui.label.undo"], [s.completeButton, "ui.boxes.complete.short"], [s.doneButton, "ui.draw.done"]];
  for (const [button, key] of names) {
    button.setAttribute("aria-label", words(key));
    button.title = words(key);
    button.querySelector(".draw-button-text").textContent = words(key);
  }
  for (const [button, key] of [[s.classAction, "ui.draw.class"], [s.duplicateAction, "ui.draw.duplicate"], [s.deleteAction, "ui.draw.delete"]]) {
    button.setAttribute("aria-label", words(key));
    button.querySelector(".draw-button-text").textContent = t(key);
  }
  s.actions.setAttribute("aria-label", words("ui.draw.actions"));
}

/**
 * Write the texts of the bars (again after a change of the language).
 * @param {Object} s - the state of the mode.
 */
function refresh(s) {
  refreshButtons(s);
  s.sheet.refresh();
  s.undoButton.setAttribute("aria-label", t("ui.label.undo"));
  s.toolButton.setAttribute("aria-label", `${t("ui.draw.tool")}: ${t(TOOL_CAPTIONS[s.tool])}`);
  s.toolButton.title = t("ui.draw.tool");
  s.toolButton.querySelector(".draw-button-text").textContent = t(TOOL_CAPTIONS[s.tool]);
  s.classPill.setAttribute("aria-label", `${t("ui.draw.class")}: ${s.current ? s.current.name : ""}`);
  s.toolPanel.setAttribute("aria-label", t("ui.draw.tool"));
  s.morePanel.setAttribute("aria-label", t("ui.draw.more"));
  s.bar.setAttribute("aria-label", t("ui.label.tools"));
}

/**
 * Show the page again: the state of the page, the history entry and the callback.
 * @param {Object} s - the state of the mode.
 * @param {boolean} [fromHistory] - true when the back gesture already took the history entry away.
 */
function close(s, fromHistory = false) {
  if (!s.opened) {
    return;
  }
  s.opened = false;
  s.sheet.close();
  s.toolMenu.close(false);
  s.moreMenu.close(false);
  s.stage.classList.remove("is-draw");
  document.body.classList.remove("is-drawing");
  if (!fromHistory && window.history.state?.draw === true) {
    window.history.back();
  }
  s.onClose();
  s.enter.focus({ preventScroll: true });
}

/**
 * Open Draw mode.
 * @param {Object} s - the state of the mode.
 * @returns {boolean} true when it opened (it does not where a mouse is the pointer).
 */
function open(s) {
  if (s.opened || !s.query.matches) {
    return false;
  }
  s.opened = true;
  s.stage.classList.add("is-draw");
  document.body.classList.add("is-drawing");
  window.history.pushState({ draw: true }, "");
  s.onOpen();
  s.closeButton.focus({ preventScroll: true });
  return true;
}

/**
 * Open the class sheet (the Class slot and the Class action of a selected box).
 * @param {Object} s - the state of the mode.
 */
function openSheet(s) {
  if (s.opened && s.picker !== null) {
    s.toolMenu.close(false);
    s.moreMenu.close(false);
    s.sheet.open(s.picker.element, s.picker.home);
  }
}

/**
 * Close the mode when the screen became wide enough for a mouse.
 * @param {Object} s - the state of the mode.
 */
function onQuery(s) {
  if (!s.query.matches) {
    close(s);
  }
}

/**
 * Give the page its class back when the person leaves while the mode is open.
 * @param {Object} s - the state of the mode.
 */
function onAbort(s) {
  if (s.opened) {
    document.body.classList.remove("is-drawing");
    s.opened = false;
  }
}

/**
 * Tell the person how to draw without dragging, once per page load, when the mode opens.
 * @param {Object} s - the state of the mode.
 * @returns {boolean} true the first time.
 */
function hint(s) {
  const first = !s.hinted;
  s.hinted = true;
  return first;
}

/**
 * Show the tool in use on the Tool slot.
 * @param {Object} s - the state of the mode.
 * @param {string} id - `select`, `box` or `pan`.
 */
function setTool(s, id) {
  s.tool = id;
  s.toolButton.replaceChildren(icon(TOOL_ICONS[id]), el("span", { class: "draw-button-text", text: t(TOOL_CAPTIONS[id]) }));
  refresh(s);
}

/**
 * Show the class a new box takes.
 * @param {Object} s - the state of the mode.
 * @param {{name: string, color: string}|null} item - the class.
 */
function setClass(s, item) {
  s.current = item;
  s.classPill.replaceChildren(...(item ? [classSwatch(item), el("span", { class: "draw-class-name", text: item.name })] : []));
  s.classPill.setAttribute("aria-label", `${t("ui.draw.class")}: ${item ? item.name : ""}`);
}

/**
 * Enable or mark the slots that follow the image.
 * @param {Object} s - the state of the mode.
 * @param {{canUndo: boolean, complete: boolean, selected: boolean}} state - what the image allows and whether a box is selected.
 */
function update(s, { canUndo, complete, selected }) {
  s.selected = selected;
  s.actions.hidden = !selected;
  s.undoButton.disabled = !canUndo;
  s.completeButton.setAttribute("aria-pressed", String(complete));
  s.completeButton.classList.toggle("is-on", complete);
}

/**
 * Wire the buttons of the bars, Peek, the back gesture and the width of the screen.
 * @param {Object} s - the state of the mode.
 */
function listen(s) {
  const { signal } = s;
  s.enter.addEventListener("click", () => open(s));
  s.classPill.addEventListener("click", () => openSheet(s));
  s.classAction.addEventListener("click", () => openSheet(s));
  s.duplicateAction.addEventListener("click", s.onDuplicate);
  s.deleteAction.addEventListener("click", s.onDelete);
  s.closeButton.addEventListener("click", () => close(s));
  s.doneButton.addEventListener("click", () => close(s));
  s.undoButton.addEventListener("click", s.onUndo);
  s.completeButton.addEventListener("click", s.onComplete);
  const release = () => s.onPeek(false);
  s.peek.addEventListener("pointerdown", () => s.onPeek(true));
  s.peek.addEventListener("pointerup", release);
  s.peek.addEventListener("pointercancel", release);
  s.peek.addEventListener("pointerleave", release);
  s.peek.addEventListener("contextmenu", (event) => event.preventDefault());  // a long press is the gesture
  window.addEventListener("popstate", () => close(s, true), { signal });
  s.query.addEventListener("change", () => onQuery(s), { signal });
  signal.addEventListener("abort", () => onAbort(s), { once: true });
}

/**
 * Create Draw mode.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.stage - the `label-stage` section (the bars are added to it).
 * @param {HTMLElement} options.work - the box that holds the image (the Draw button floats over it).
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @param {string[]} options.tools - the ids of the tools of the type (`select`, `box`, `pan`).
 * @param {Function} options.onOpen - called when the mode opens.
 * @param {Function} options.onClose - called when it closes.
 * @param {Function} options.onTool - called with the id of the tool chosen in the popover.
 * @param {Function} options.onUndo - called by the Undo slot.
 * @param {Function} options.onComplete - called by the Complete slot.
 * @param {Function} options.onPeek - called with true while Peek is held, and false when it is let go.
 * @param {Function} options.onDuplicate - called by Duplicate in the action bar of the selected box.
 * @param {Function} options.onDelete - called by Delete in the action bar of the selected box.
 * @param {Function} options.moreItems - gives the items of the "more" menu, `{label, icon, onSelect, disabled?}`.
 * @param {Function} [options.words] - translates the texts that name the boxes (`t`, or the words of a
 *   segmentation type from `components/shape-words.js`).
 * @returns {Object} the mode: `open`, `close(fromHistory)`, `isOpen`, `enter` (the button), `save` (the holder of the
 *   save state), `hint` (true once per page load), `setPosition(text)` ("Image 12 of 40"), `setTool(id)`,
 *   `setClass(item)`, `setPicker(element, home)` (the class picker of the screen and where it lives while the sheet is
 *   closed), `openSheet`, `closeSheet`, `update({canUndo, complete, selected})` and `refresh`.
 */
export function createDrawMode(options) {
  const s = createState(options);
  s.stage.prepend(s.top);
  s.stage.append(s.bar);
  s.sheet = createDrawSheet({ stage: s.stage, onClose: () => s.classPill.focus({ preventScroll: true }) });
  s.work.append(s.enter, s.actions);
  s.toolMenu = createPopover({ wrapper: s.toolWrap, button: s.toolButton, panel: s.toolPanel, onOpen: () => s.toolPanel.replaceChildren(...s.tools.map((id) => toolTile(s, id))) });
  s.moreMenu = createPopover({ wrapper: s.moreWrap, button: s.moreButton, panel: s.morePanel, onOpen: () => s.morePanel.replaceChildren(...s.moreItems().map((item) => moreRow(s, item))) });
  listen(s);
  refresh(s);
  return {
    open: () => open(s),
    close: (fromHistory = false) => close(s, fromHistory),
    isOpen: () => s.opened,
    enter: s.enter,
    save: s.save,
    hint: () => hint(s),
    setPosition: (text) => (s.position.textContent = text),
    setTool: (id) => setTool(s, id),
    setClass: (item) => setClass(s, item),
    update: (state) => update(s, state),
    refresh: () => refresh(s),
    setPicker: (element, home) => (s.picker = { element, home }),
    openSheet: () => openSheet(s),
    closeSheet: () => s.sheet.close(),
  };
}
