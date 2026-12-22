/**
 * The sizes, times and opacities the polygon editor uses (screen pixels unless said otherwise).
 * @module components/shapes/polygon-config
 */

export const COARSE = "(pointer: coarse), (max-width: 767px)";

/** The reach of a vertex with a mouse (half of the 24 px hit area); a finger uses half of `TOUCH_HIT_PX`. */
export const VERTEX_REACH_PX = 12;

/** How near an edge the pointer shows its handle, screen pixels (16 on touch). */
export const EDGE_REACH_PX = 8;

/** The snap radius, screen pixels (`--snap-radius`; 16 on touch). */
export const SNAP_PX = 8;

/** A vertex within this many screen pixels of the border of the image goes on the border. */
export const BORDER_PX = 6;

/** Two clicks this close in time and place are a double click: the second one closes the polygon. */
export const DOUBLE_MS = 400;

export const DOUBLE_PX = 6;

export const MESSAGE_MS = 2500;

export const NEW_SHARE = 0.2;

export const DUPLICATE_SHIFT = 0.02;

export const CHIP_MIN_WIDTH = 48;

/** The room a chip needs above its shape (16 px of tag on the 3 px outline of a selected shape); with less, it sits inside. */
export const CHIP_ROOM = 19;

/** The stacked strokes of an outline, in screen pixels: white halo, black line, class colour (each centred). */
const OUTLINE = { white: 5, black: 4, line: 2 };

/** The fill added to a hovered or a selected mask (`--mask-hover-boost`, `--mask-select-boost`), and the opacity of
 * a dimmed one (`--overlay-dim`). */
export const HOVER_BOOST = 0.15;

export const SELECT_BOOST = 0.2;

export const DIM = 0.4;

/** The opacity of the outline of a mask: at rest, dimmed (another shape is hovered), and when hovered or selected it is 1. */
export const EDGE_ALPHA = 0.85;

export const EDGE_DIM = 0.4;
