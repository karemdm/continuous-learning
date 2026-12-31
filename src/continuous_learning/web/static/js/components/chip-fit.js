/**
 * Keep the chips of the boxes (the class chip of a box, the tag of a suggestion) inside the image: a chip sits at the
 * left edge of its box, so one near the right edge of the image would run out of it and be cut by the canvas. Such a
 * chip is anchored to the right edge of its box instead (the class `is-flip`); one wider than the room on both sides
 * of its box starts at the left edge of the image (`--chip-shift`). On a crowded image the chips that would
 * cover another chip fold into a tick (the class `is-tick`).
 * @module components/chip-fit
 */

/**
 * Flip the chips that would end past the right edge of the surface. The edges are all read before any class is
 * written, so the page lays out once.
 * @param {HTMLElement} surface - the layer of the image the chips are drawn in.
 * @param {string} selector - the chips, as a selector (for example `.box-chip`).
 * @param {HTMLElement} [within] - the part of the surface whose chips are checked (default: all of it).
 */
export function keepChipsInside(surface, selector, within = surface) {
  const bound = surface.getBoundingClientRect();
  if (bound.width === 0) {
    return;
  }
  const chips = [...within.querySelectorAll(selector)];
  for (const chip of chips) {
    chip.classList.remove("is-flip");
    chip.style.removeProperty("--chip-shift");
  }
  const past = chips.map((chip) => [chip, chip.getBoundingClientRect()]).filter(([, rect]) => rect.right > bound.right + 0.5);
  for (const [chip] of past) {
    chip.classList.add("is-flip");
  }
  // a chip that ran past the right edge and, flipped, would start before the left one: it starts at the left edge
  // (the shift is in the units of the surface, which the zoom scales)
  const scale = surface.offsetWidth > 0 ? bound.width / surface.offsetWidth : 1;
  const wide = past.filter(([chip]) => chip.getBoundingClientRect().left < bound.left - 0.5);
  for (const [chip, rect] of wide) {
    chip.classList.remove("is-flip");
    chip.style.setProperty("--chip-shift", `${(bound.left - rect.left) / scale}px`);
  }
}

/**
 * Rank a chip for the place on a crowded image: the chip of the hovered shape first, then the selected ones.
 * @param {HTMLElement} chip - the chip.
 * @returns {number} 2 when its shape is hovered, 1 when it is selected, 0 otherwise.
 */
function rankOf(chip) {
  if (chip.closest(".is-hovered") !== null) {
    return 2;
  }
  return chip.closest(".is-selected") !== null ? 1 : 0;
}

/**
 * Tell whether two rectangles on screen cover each other.
 * @param {DOMRect} a - one rectangle.
 * @param {DOMRect} b - the other one.
 * @returns {boolean} true when they share some area.
 */
function overlaps(a, b) {
  return a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
}

/**
 * Fold into a small colour tick (the class `is-tick`) every chip that would cover a chip already shown, so on a
 * crowded image no tag hides another one. The chip of the hovered shape and the chip of a shape selected alone are
 * never folded; the chips of a selected group come next, then the others in the order they are drawn. Every
 * rectangle is read before any class is written.
 * @param {HTMLElement[]} chips - the chips of the layer, in the order they are drawn.
 */
export function tickCrowdedChips(chips) {
  for (const chip of chips) {
    chip.classList.remove("is-tick");
  }
  const rects = chips.map((chip) => chip.getBoundingClientRect());
  const ranks = chips.map(rankOf);
  const alone = ranks.filter((rank) => rank === 1).length === 1;
  const order = [...chips.keys()].sort((a, b) => ranks[b] - ranks[a]);
  const shown = [];
  const folded = [];
  for (const at of order) {
    const kept = ranks[at] === 2 || (ranks[at] === 1 && alone);
    if (!kept && shown.some((rect) => overlaps(rect, rects[at]))) {
      folded.push(chips[at]);
    } else {
      shown.push(rects[at]);
    }
  }
  for (const chip of folded) {
    chip.classList.add("is-tick");
  }
}

/**
 * Keep every chip of a layer inside the image, then fold the ones that would cover another chip.
 * @param {HTMLElement} surface - the layer of the image the chips are drawn in.
 * @param {string} selector - the chips, as a selector (for example `.box-chip`).
 */
export function fitChips(surface, selector) {
  keepChipsInside(surface, selector);
  tickCrowdedChips([...surface.querySelectorAll(selector)]);
}
