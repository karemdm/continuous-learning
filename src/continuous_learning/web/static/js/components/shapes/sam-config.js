/**
 * The numbers, keys and names of click-to-segment.
 * @module components/shapes/sam-config
 */

/** A pointer that moves more than this many screen pixels draws a box instead of a point. */
export const DRAG_PX = 4;

/** A mask over this share of the image shows the strip "This covers almost the whole image". */
export const WIDE_SHARE = 0.8;

/** How long a mask may take before the tool says it is still computing, ms. */
export const SLOW_MS = 600;

/** How often the encoder job is asked about while an image is prepared, ms. */
export const POLL_MS = 700;

/** The side of a candidate thumbnail, screen pixels. */
export const THUMB_PX = 64;

/** The room, in screen pixels, between the list of candidates and the object, and between it and the frame edges. */
export const POPOVER_GAP = 8;

/** The text keys of the names of three candidates, by area. */
export const NAMES = ["ui.sam.candidate.part", "ui.sam.candidate.piece", "ui.sam.candidate.whole"];

/** The text keys of the tooltips of three candidates (what each covers), in the order of `NAMES`. */
export const HINTS = ["ui.sam.candidate.part_hint", "ui.sam.candidate.piece_hint", "ui.sam.candidate.whole_hint"];

/** The setting that says which network segments: a component id (`sam21`, the default, or `mobilesam`, the fast mode). */
export const ENGINE_KEY = "sam_engine";

export const DEFAULT_ENGINE = "sam21";

/** The opacity of the preview fill (the design asks 50 %). */
export const PREVIEW_ALPHA = 0.5;

/** The states of a job that has ended (an interrupted job is `failed` with the error code `interrupted`). */
export const ENDED = new Set(["done", "failed", "cancelled"]);
