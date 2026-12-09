/**
 * The settings keys and numbers of the Label screen.
 * @module components/label/label-config
 */

export const AUTO_KEY = "label_auto_advance";

/** The order of To label and Suggestions to review, remembered per project and type (`label_order.<id>.<type>`). */
export const ORDER_KEY = "label_order";

export const QUEUE_KEY = "label_queue";

export const TAB_KEY = "label_tab";

/** From this width the queue is open the first time (a narrower window keeps the room for the image). */
export const QUEUE_OPEN_FROM = "(min-width: 1600px)";

export const SUMMARY_DELAY_MS = 400;

export const PRELOAD_AHEAD = 2;

export const DIGIT = /^(Digit|Numpad)([1-9])$/;
