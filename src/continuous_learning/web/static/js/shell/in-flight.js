/**
 * One guard for actions that must not run twice at once: a double click on a primary button of a dialog, or two
 * quick presses of Mark complete that would reach the next image. A key is held while its action runs (and,
 * with `hold`, for a short time after), and a press on a held key is ignored.
 * @module shell/in-flight
 */

/** What `guarded` gives when the key was already held and the action did not run. */
export const SKIPPED = Symbol("skipped");

/** The time a press is ignored after an action moved to the next item (longer than a double click). */
export const SETTLE_MS = 600;

const held = new Set();

/**
 * Tell whether a key is held.
 * @param {*} key - any value: a string, or an object such as the action of a dialog.
 * @returns {boolean} true while its action runs or its hold lasts.
 */
export function busy(key) {
  return held.has(key);
}

/**
 * Hold a key for a time, so the presses that follow at once are ignored.
 * @param {*} key - the key.
 * @param {number} [ms=SETTLE_MS] - how long.
 */
export function hold(key, ms = SETTLE_MS) {
  held.add(key);
  window.setTimeout(() => held.delete(key), ms);
}

/**
 * Run an action unless the same key is held; the key stays held until the action settles.
 * @param {*} key - the key.
 * @param {Function} action - the action (sync or async).
 * @returns {Promise<*>} what the action gave, or `SKIPPED` when it did not run.
 */
export async function guarded(key, action) {
  if (held.has(key)) {
    return SKIPPED;
  }
  held.add(key);
  try {
    return await action();
  } finally {
    held.delete(key);
  }
}
