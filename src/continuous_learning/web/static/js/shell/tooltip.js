/**
 * One tooltip for the whole interface, so the help that a control carries in its `title` reaches every person, not
 * only a mouse that hovers:
 * - a keyboard focus (`:focus-visible`) shows it at once, for any title;
 * - a mouse shows it after a short pause, for a title of a few words or more (a one- or two-word title keeps the
 *   tooltip of the browser);
 * - on a touch screen a long press shows it, and the next touch elsewhere hides it.
 * While it is shown, the title of the control moves into the tooltip (so the browser does not draw a second one) and
 * the control is described by the tooltip (`aria-describedby`), so a screen reader still reads the text. Escape hides
 * it without moving the focus, the pointer can move onto it to read or select it, and it never covers its control.
 * It also goes away by itself when its control is removed or hidden, or when a dialog opens over it.
 * @module shell/tooltip
 */

/** A title of at least this many words gets the tooltip on a mouse hover (a shorter one keeps the native one). */
export const HOVER_MIN_WORDS = 4;
const HOVER_DELAY_MS = 450;
const HIDE_GRACE_MS = 150;  // time for the pointer to move from the control onto the tooltip
const LONG_PRESS_MS = 500;
const WATCH_MS = 200;  // how often a shown tooltip checks that its control is still there
const PRESS_SLOP_PX = 10;  // a finger that moves less than this is still a press, not a scroll
const GAP_PX = 6;
const EDGE_PX = 8;
const TIP_ID = "cl-tooltip";

const state = { tip: null, owner: null, title: "", described: null, showTimer: 0, hideTimer: 0, watchTimer: 0, pressTimer: 0, pressed: false, pressX: 0, pressY: 0, touch: false };

/**
 * The number of words of a text.
 * @param {string} text - the text.
 * @returns {number} its words.
 */
export function wordCount(text) {
  return text.trim().split(/\s+/).filter(Boolean).length;
}

/**
 * The control whose title a tooltip should show: the nearest element with a non-empty title.
 * @param {EventTarget|null} target - where the event happened.
 * @returns {HTMLElement|null} the control, or null.
 */
function ownerOf(target) {
  const owner = target instanceof Element ? target.closest("[title]") : null;
  return owner && owner.getAttribute("title").trim() !== "" ? owner : null;
}

/**
 * The tooltip element, made on first use.
 * @returns {HTMLElement} the tooltip.
 */
function tipElement() {
  if (!state.tip) {
    state.tip = document.createElement("div");
    state.tip.id = TIP_ID;
    state.tip.className = "tooltip";
    state.tip.setAttribute("role", "tooltip");
    state.tip.hidden = true;
    state.tip.addEventListener("pointerenter", () => clearTimeout(state.hideTimer));
    state.tip.addEventListener("pointerleave", () => hideSoon());
  }
  return state.tip;
}

/**
 * Put the tooltip next to its control: above it when there is room, else below, kept inside the window.
 * @param {HTMLElement} tip - the shown tooltip.
 * @param {HTMLElement} owner - the control.
 */
function place(tip, owner) {
  const box = owner.getBoundingClientRect();
  tip.style.maxInlineSize = `${Math.min(320, window.innerWidth - 2 * EDGE_PX)}px`;
  tip.style.insetInlineStart = "0px";  // measured at the start of the window, where nothing narrows it
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;
  const centre = box.left + box.width / 2 - width / 2;
  tip.style.insetInlineStart = `${Math.min(Math.max(EDGE_PX, centre), Math.max(EDGE_PX, window.innerWidth - width - EDGE_PX))}px`;
  const above = box.top - GAP_PX - height >= EDGE_PX;
  tip.style.insetBlockStart = `${above ? box.top - GAP_PX - height : box.bottom + GAP_PX}px`;
}

/**
 * Tell whether the control of the shown tooltip is gone: removed, hidden, in a closed dialog, or under a dialog
 * that opened after the tooltip (the control is then out of reach).
 * @param {HTMLElement} owner - the control.
 * @returns {boolean} true when the tooltip no longer belongs on screen.
 */
function isGone(owner) {
  if (!owner.isConnected || owner.closest("[hidden]") || owner.closest("dialog:not([open])")) {
    return true;
  }
  const open = [...document.querySelectorAll("dialog[open]")];
  return open.length > 0 && !open.at(-1).contains(owner);
}

/**
 * Show the title of a control in the tooltip.
 * @param {HTMLElement} owner - the control.
 */
export function showTip(owner) {
  clearTimeout(state.showTimer);
  clearTimeout(state.hideTimer);
  if (state.owner === owner && !state.tip.hidden) {
    return;
  }
  hideTip();
  const text = owner.getAttribute("title")?.trim() ?? "";
  if (text === "" || !owner.isConnected) {
    return;
  }
  const tip = tipElement();
  tip.textContent = text;
  (owner.closest("dialog[open]") ?? document.body).append(tip);  // a modal dialog is in the top layer: the tip goes in it
  state.owner = owner;
  state.title = owner.getAttribute("title");
  state.described = owner.getAttribute("aria-describedby");
  owner.removeAttribute("title");  // the browser draws no second tooltip
  owner.setAttribute("aria-describedby", [state.described, TIP_ID].filter(Boolean).join(" "));
  tip.hidden = false;
  place(tip, owner);
  state.watchTimer = setInterval(() => state.owner && isGone(state.owner) && hideTip(), WATCH_MS);
}

/**
 * Hide the tooltip and give its control back its title and its description.
 */
export function hideTip() {
  clearInterval(state.watchTimer);
  clearTimeout(state.showTimer);
  clearTimeout(state.hideTimer);
  const owner = state.owner;
  if (state.tip) {
    state.tip.hidden = true;
  }
  if (!owner) {
    return;
  }
  if (!owner.hasAttribute("title")) {  // a script may have written a new title meanwhile: that one stays
    owner.setAttribute("title", state.title);
  }
  if (state.described) {
    owner.setAttribute("aria-describedby", state.described);
  } else {
    owner.removeAttribute("aria-describedby");
  }
  state.owner = null;
}

/**
 * Hide the tooltip after a short grace, so the pointer can reach it.
 */
function hideSoon() {
  clearTimeout(state.hideTimer);
  state.hideTimer = setTimeout(hideTip, HIDE_GRACE_MS);
}

/**
 * A mouse came over an element: show the tooltip of a long title after a pause.
 * @param {PointerEvent} event - the event.
 */
function onPointerOver(event) {
  if (event.pointerType !== "mouse" || state.tip?.contains(event.target)) {
    return;
  }
  const owner = ownerOf(event.target);
  if (owner === state.owner && owner) {
    clearTimeout(state.hideTimer);
    return;
  }
  clearTimeout(state.showTimer);
  if (owner && wordCount(owner.getAttribute("title")) >= HOVER_MIN_WORDS) {
    state.showTimer = setTimeout(() => showTip(owner), HOVER_DELAY_MS);
  }
}

/**
 * A mouse left an element: hide the tooltip of the control it leaves (after the grace).
 * @param {PointerEvent} event - the event.
 */
function onPointerOut(event) {
  if (event.pointerType !== "mouse") {
    return;
  }
  clearTimeout(state.showTimer);
  if (state.owner && !state.owner.contains(event.relatedTarget) && !state.tip.contains(event.relatedTarget)) {
    hideSoon();
  }
}

/**
 * A control got the focus: a keyboard focus shows its tooltip at once.
 * @param {FocusEvent} event - the event.
 */
function onFocusIn(event) {
  const owner = ownerOf(event.target);
  if (owner && event.target.matches?.(":focus-visible")) {
    showTip(owner);
  }
}

/**
 * A touch started: a long press on a control with a title shows its tooltip; a touch elsewhere hides it.
 * @param {PointerEvent} event - the event.
 */
function onPointerDown(event) {
  clearTimeout(state.pressTimer);
  state.pressed = false;
  if (state.owner && !state.tip.contains(event.target)) {
    hideTip();
  }
  state.touch = event.pointerType === "touch";
  const owner = state.touch ? ownerOf(event.target) : null;
  if (owner) {
    state.pressX = event.clientX;
    state.pressY = event.clientY;
    state.pressTimer = setTimeout(() => {
      state.pressed = true;
      showTip(owner);
    }, LONG_PRESS_MS);
  }
}

/**
 * A finger that moves (a scroll, a drag) is no long press.
 * @param {PointerEvent} event - the event.
 */
function onPointerMove(event) {
  if (Math.hypot(event.clientX - state.pressX, event.clientY - state.pressY) > PRESS_SLOP_PX) {
    clearTimeout(state.pressTimer);
  }
}

/**
 * The tap that ends a long press only showed the tooltip: it does not also press the control.
 * @param {MouseEvent} event - the click.
 */
function onClick(event) {
  if (state.pressed) {
    state.pressed = false;
    event.preventDefault();
    event.stopImmediatePropagation();
  }
}

/**
 * Escape hides the tooltip without moving the focus (and does nothing else).
 * @param {KeyboardEvent} event - the event.
 */
function onKeyDown(event) {
  if (event.key === "Escape" && state.owner) {
    hideTip();
    event.preventDefault();
    event.stopImmediatePropagation();
  }
}

/**
 * A long press of a finger on a control with a title shows its tooltip instead of the menu of the browser (the
 * browser may call the press long before the timer does).
 * @param {Event} event - the context menu event.
 */
function onContextMenu(event) {
  const owner = state.touch ? ownerOf(event.target) : null;
  if (state.pressed || owner) {
    event.preventDefault();
  }
  if (owner && !state.pressed) {
    clearTimeout(state.pressTimer);
    state.pressed = true;
    showTip(owner);
  }
}

/**
 * Start the tooltip of the interface. Call it once.
 */
export function initTooltips() {
  document.addEventListener("pointerover", onPointerOver);
  document.addEventListener("pointerout", onPointerOut);
  document.addEventListener("focusin", onFocusIn);
  document.addEventListener("focusout", (event) => {
    if (state.owner && state.owner.contains(event.target)) {
      hideTip();
    }
  });
  document.addEventListener("pointerdown", onPointerDown);
  document.addEventListener("pointermove", onPointerMove);
  for (const name of ["pointerup", "pointercancel"]) {
    document.addEventListener(name, () => clearTimeout(state.pressTimer));
  }
  window.addEventListener("click", onClick, true);
  document.addEventListener("contextmenu", onContextMenu);
  window.addEventListener("keydown", onKeyDown, true);
  window.addEventListener("scroll", hideTip, true);
  window.addEventListener("resize", hideTip);
  window.addEventListener("hashchange", hideTip);
}
