/**
 * Keep the chips of the boxes (the class chip of a box, the tag of a suggestion) inside the image: a chip sits at the
 * left edge of its box, so one near the right edge of the image would run out of it and be cut by the canvas. Such a
 * chip is anchored to the right edge of its box instead (the class `is-flip`).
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
  }
  const past = chips.filter((chip) => chip.getBoundingClientRect().right > bound.right + 0.5);
  for (const chip of past) {
    chip.classList.add("is-flip");
  }
}
