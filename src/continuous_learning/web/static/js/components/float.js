/**
 * Place a floating panel (a popover) next to its button on top of the page: `position: fixed`, so a container that
 * scrolls or clips (a table frame, a toolbar) never cuts it, kept inside the window on both sides, and above the
 * button when there is no room below.
 * @module components/float
 */

const GAP_PX = 4;
const EDGE_PX = 8;

/**
 * Place a shown panel next to its button.
 * @param {HTMLElement} panel - the panel (already shown, so it has a size).
 * @param {HTMLElement} button - the button that opened it.
 */
export function placeFloating(panel, button) {
  panel.style.maxInlineSize = `${window.innerWidth - 2 * EDGE_PX}px`;  // before measuring: a wide panel shrinks
  panel.style.position = "fixed";
  panel.style.insetInlineStart = "0px";
  panel.style.insetInlineEnd = "auto";
  const box = button.getBoundingClientRect();
  const width = panel.offsetWidth;
  const below = window.innerHeight - box.bottom - GAP_PX - EDGE_PX;
  const showBelow = panel.offsetHeight <= below || box.top < below;
  const start = Math.min(Math.max(EDGE_PX, box.left), Math.max(EDGE_PX, window.innerWidth - width - EDGE_PX));
  panel.style.insetInlineStart = `${start}px`;
  panel.style.insetBlockStart = showBelow ? `${box.bottom + GAP_PX}px` : "auto";
  panel.style.insetBlockEnd = showBelow ? "auto" : `${window.innerHeight - box.top + GAP_PX}px`;
}

/**
 * Give the panel back the place its stylesheet gives it.
 * @param {HTMLElement} panel - the panel.
 */
export function unplaceFloating(panel) {
  for (const name of ["position", "maxInlineSize", "insetInlineStart", "insetInlineEnd", "insetBlockStart", "insetBlockEnd"]) {
    panel.style[name] = "";
  }
}
