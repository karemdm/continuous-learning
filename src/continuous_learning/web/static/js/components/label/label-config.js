/**
 * The settings keys and numbers of the Label screen.
 * @module components/label/label-config
 */

export const AUTO_KEY = "label_auto_advance";

/** The order of To label and Suggestions to review, remembered per project and type (`label_order.<id>.<type>`). */
export const ORDER_KEY = "label_order";

export const QUEUE_KEY = "label_queue";

/** The side panel tab, remembered per project (`label_tab.<id>`). */
export const TAB_KEY = "label_tab";

/** From this width the queue is open the first time (a narrower window keeps the room for the image). */
export const QUEUE_OPEN_FROM = "(min-width: 1600px)";

export const SUMMARY_DELAY_MS = 400;

export const PRELOAD_AHEAD = 2;

/** A pointer that moves less than this between press and release is a click, not a drag (boxes, polygons, review). */
export const CLICK_PX = 4;

/** From this many suggestions only the selected or hovered one shows its tag; the others a small tick. */
export const DENSE_FROM = 3;

/** How long a toast that offers Undo stays on screen. */
export const UNDO_TOAST_MS = 6000;

/** The group of the messages of the answers, with Undo: one at a time, closed when a change is taken back. */
export const ANSWER_TOASTS = "review-answer";
