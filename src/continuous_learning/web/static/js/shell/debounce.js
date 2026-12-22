/**
 * Run a function a moment after the last call: a search box or a preview that asks the server only once the
 * person stops typing.
 * @module shell/debounce
 */

/**
 * Make a function that waits `delay` ms after its last call before it runs `callback`.
 * @param {Function} callback - what to run, with the arguments of the last call.
 * @param {number} delay - milliseconds to wait after the last call.
 * @returns {Function} the delayed function; its `cancel()` drops the call that is waiting, if any.
 */
export function debounce(callback, delay) {
  let timer = 0;
  const delayed = (...args) => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => callback(...args), delay);
  };
  delayed.cancel = () => window.clearTimeout(timer);
  return delayed;
}
