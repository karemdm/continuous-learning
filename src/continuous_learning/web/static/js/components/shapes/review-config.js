/**
 * The numbers and words of the review of mask suggestions.
 * @module components/shapes/review-config
 */

export const DENSE_FROM = 3;  // from this many suggestions only the selected or hovered one shows its tag; the others a small tick

export const UNDO_TOAST_MS = 5000;

export const FILL_PX = 1024;  // the longest side of the picture of a suggestion on screen

export const FILL_ALPHA = 0.32;

export const FILL_ALPHA_SELECTED = 0.55;

export const LEVELS = ["likely", "uncertain"];

/** The word for each kind of suggestion (a mask is one object; a region is the pixels of a class). */
export const KIND_WORDS = { mask: "ui.maskreview.kind.mask", region: "ui.maskreview.kind.region" };
