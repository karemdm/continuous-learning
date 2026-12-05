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
 * @returns {Object} the mode: `open`, `close`, `isOpen`, `enter` (the button), `save` (the holder of the save
 *   state), `setPosition`, `setTool`, `setClass`, `setPicker`, `openSheet`, `closeSheet`, `update` and `refresh`.
 */
export function createDrawMode({ stage, work, signal, tools, onOpen, onClose, onTool, onUndo, onComplete, onPeek, onDuplicate, onDelete, moreItems, words = t }) {
  const query = window.matchMedia(DRAW_QUERY);
  let opened = false;
  let tool = "select";
  let current = null;
  let hinted = false;
  let picker = null;  // `{element, home}`: the class picker and the place it lives in
  let selected = false;

  const closeButton = barButton("close", "btn-ghost draw-close");
  const position = el("span", { class: "draw-position" });
  const save = el("span", { class: "draw-save", "aria-hidden": "true" });
  const peek = barButton("eye", "btn-ghost draw-peek");
  const morePanel = el("div", { class: "draw-panel draw-more-panel", role: "menu", hidden: true });
  const moreButton = barButton("more", "btn-ghost draw-more");
  moreButton.setAttribute("aria-haspopup", "menu");
  const moreWrap = el("div", { class: "draw-pop" }, moreButton, morePanel);
  const top = el("div", { class: "draw-top" }, closeButton, position, save, peek, moreWrap);

  const toolPanel = el("div", { class: "draw-panel draw-tool-panel", role: "menu", hidden: true });
  const toolButton = barButton("pointer", "btn-secondary draw-tool");
  toolButton.setAttribute("aria-haspopup", "menu");
  const toolWrap = el("div", { class: "draw-pop draw-pop-tool" }, toolButton, toolPanel);
  const classPill = el("button", { type: "button", class: "draw-class", "aria-haspopup": "dialog" });
  const undoButton = barButton("undo", "btn-secondary draw-undo");
  const completeButton = barButton("check", "btn-secondary draw-complete");
  const doneButton = barButton("check", "btn-primary draw-done");
  const bar = el("div", { class: "draw-bar", role: "toolbar" }, toolWrap, classPill, undoButton, completeButton, doneButton);
  stage.prepend(top);
  stage.append(bar);
  const sheet = createDrawSheet({ stage, onClose: () => classPill.focus({ preventScroll: true }) });
  const classAction = barButton("tag", "btn-secondary draw-action-class");
  const duplicateAction = barButton("copy", "btn-secondary draw-action-duplicate");
  const deleteAction = barButton("trash", "btn-secondary btn-danger-outline draw-action-delete");
  const actions = el("div", { class: "draw-actions", role: "toolbar", hidden: true }, classAction, duplicateAction, deleteAction);

  const enter = el("button", { type: "button", class: "btn btn-primary draw-enter" }, icon("box"), el("span", { class: "draw-enter-text" }));
  work.append(enter, actions);

  const toolMenu = createPopover({
    wrapper: toolWrap,
    button: toolButton,
    panel: toolPanel,
    onOpen: () => toolPanel.replaceChildren(...tools.map((id) => {
      const tile = el("button", { type: "button", class: "popover-item draw-tile", role: "menuitemradio", "aria-checked": String(id === tool), "data-tool": id }, icon(TOOL_ICONS[id]), el("span", { text: t(TOOL_CAPTIONS[id]) }));
      tile.addEventListener("click", () => { toolMenu.close(true); onTool(id); });
      return tile;
    })),
  });
  const moreMenu = createPopover({
    wrapper: moreWrap,
    button: moreButton,
    panel: morePanel,
    onOpen: () => morePanel.replaceChildren(...moreItems().map((item) => {
      const row = el("button", { type: "button", class: "popover-item draw-row", role: "menuitem", disabled: item.disabled === true }, icon(item.icon), el("span", { text: item.label }));
      row.addEventListener("click", () => { moreMenu.close(true); item.onSelect(); });
      return row;
    })),
  });

  /**
   * Write the texts of the bars (again after a change of the language).
   */
  function refresh() {
    enter.querySelector(".draw-enter-text").textContent = t("ui.draw.enter");
    enter.title = words("ui.draw.enter_hint");
    enter.setAttribute("aria-label", words("ui.draw.enter_hint"));
    const names = [[closeButton, "ui.draw.close"], [peek, "ui.draw.peek"], [moreButton, "ui.draw.more"], [undoButton, "ui.label.undo"], [completeButton, "ui.boxes.complete.short"], [doneButton, "ui.draw.done"]];
    for (const [button, key] of names) {
      button.setAttribute("aria-label", words(key));
      button.title = words(key);
      button.querySelector(".draw-button-text").textContent = words(key);
    }
    for (const [button, key] of [[classAction, "ui.draw.class"], [duplicateAction, "ui.draw.duplicate"], [deleteAction, "ui.draw.delete"]]) {
      button.setAttribute("aria-label", words(key));
      button.querySelector(".draw-button-text").textContent = t(key);
    }
    actions.setAttribute("aria-label", words("ui.draw.actions"));
    sheet.refresh();
    undoButton.setAttribute("aria-label", t("ui.label.undo"));
    toolButton.setAttribute("aria-label", `${t("ui.draw.tool")}: ${t(TOOL_CAPTIONS[tool])}`);
    toolButton.title = t("ui.draw.tool");
    toolButton.querySelector(".draw-button-text").textContent = t(TOOL_CAPTIONS[tool]);
    classPill.setAttribute("aria-label", `${t("ui.draw.class")}: ${current ? current.name : ""}`);
    toolPanel.setAttribute("aria-label", t("ui.draw.tool"));
    morePanel.setAttribute("aria-label", t("ui.draw.more"));
    bar.setAttribute("aria-label", t("ui.label.tools"));
  }

  /**
   * Show the page again: the state of the page, the history entry and the callback.
   * @param {boolean} fromHistory - true when the back gesture already took the history entry away.
   */
  function close(fromHistory = false) {
    if (!opened) {
      return;
    }
    opened = false;
    sheet.close();
    toolMenu.close(false);
    moreMenu.close(false);
    stage.classList.remove("is-draw");
    document.body.classList.remove("is-drawing");
    if (!fromHistory && window.history.state?.draw === true) {
      window.history.back();
    }
    onClose();
    enter.focus({ preventScroll: true });
  }

  /**
   * Open Draw mode.
   * @returns {boolean} true when it opened (it does not where a mouse is the pointer).
   */
  function open() {
    if (opened || !query.matches) {
      return false;
    }
    opened = true;
    stage.classList.add("is-draw");
    document.body.classList.add("is-drawing");
    window.history.pushState({ draw: true }, "");
    onOpen();
    closeButton.focus({ preventScroll: true });
    return true;
  }

  /**
   * Open the class sheet (the Class slot and the Class action of a selected box).
   */
  function openSheet() {
    if (opened && picker !== null) {
      toolMenu.close(false);
      moreMenu.close(false);
      sheet.open(picker.element, picker.home);
    }
  }

  enter.addEventListener("click", open);
  classPill.addEventListener("click", openSheet);
  classAction.addEventListener("click", openSheet);
  duplicateAction.addEventListener("click", onDuplicate);
  deleteAction.addEventListener("click", onDelete);
  closeButton.addEventListener("click", () => close());
  doneButton.addEventListener("click", () => close());
  undoButton.addEventListener("click", onUndo);
  completeButton.addEventListener("click", onComplete);
  const release = () => onPeek(false);
  peek.addEventListener("pointerdown", () => onPeek(true));
  peek.addEventListener("pointerup", release);
  peek.addEventListener("pointercancel", release);
  peek.addEventListener("pointerleave", release);
  peek.addEventListener("contextmenu", (event) => event.preventDefault());  // a long press is the gesture
  window.addEventListener("popstate", () => close(true), { signal });
  query.addEventListener("change", () => { if (!query.matches) { close(); } }, { signal });
  signal.addEventListener("abort", () => {
    if (opened) {
      document.body.classList.remove("is-drawing");
      opened = false;
    }
  }, { once: true });
  refresh();

  return {
    open,
    close,
    isOpen: () => opened,
    enter,
    save,
    /**
     * Tell the person how to draw without dragging, once per page load, when the mode opens.
     * @returns {boolean} true the first time.
     */
    hint() {
      const first = !hinted;
      hinted = true;
      return first;
    },
    /**
     * Write the position in the queue ("Image 12 of 40").
     * @param {string} text - the text.
     */
    setPosition(text) {
      position.textContent = text;
    },
    /**
     * Show the tool in use on the Tool slot.
     * @param {string} id - `select`, `box` or `pan`.
     */
    setTool(id) {
      tool = id;
      toolButton.replaceChildren(icon(TOOL_ICONS[id]), el("span", { class: "draw-button-text", text: t(TOOL_CAPTIONS[id]) }));
      refresh();
    },
    /**
     * Show the class a new box takes.
     * @param {{name: string, color: string}|null} item - the class.
     */
    setClass(item) {
      current = item;
      classPill.replaceChildren(...(item ? [classSwatch(item), el("span", { class: "draw-class-name", text: item.name })] : []));
      classPill.setAttribute("aria-label", `${t("ui.draw.class")}: ${item ? item.name : ""}`);
    },
    /**
     * Enable or mark the slots that follow the image.
     * @param {{canUndo: boolean, complete: boolean, selected: boolean}} state - what the image allows and whether a box is selected.
     */
    update({ canUndo, complete, selected: hasSelection }) {
      selected = hasSelection;
      actions.hidden = !selected;
      undoButton.disabled = !canUndo;
      completeButton.setAttribute("aria-pressed", String(complete));
      completeButton.classList.toggle("is-on", complete);
    },
    refresh,
    /**
     * Give Draw mode the class picker of the screen, to show it in the sheet.
     * @param {HTMLElement} element - the picker.
     * @param {HTMLElement} home - where it lives when the sheet is closed.
     */
    setPicker(element, home) {
      picker = { element, home };
    },
    openSheet,
    closeSheet: () => sheet.close(),
  };
}
