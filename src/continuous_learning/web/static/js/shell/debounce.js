/**
 * Run a function a moment after the last call: a search box or a preview that asks the server only once the
 * person stops typing.
 * @module shell/debounce
 */

/** A function that runs `delay` ms after its last call, with the arguments of that call. */
export class Debounce {
  /**
   * Set up the delayed function.
   * @param {Function} callback - what to run.
   * @param {number} delay - milliseconds to wait after the last call.
   */
  constructor(callback, delay) {
    this.callback = callback;
    this.delay = delay;
    this.timer = 0;
  }

  /**
   * Ask for a run `delay` ms from now; a run that was waiting is dropped.
   * @param {...*} args - the arguments of the run.
   */
  run(...args) {
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => this.callback(...args), this.delay);
  }

  /** Drop the run that is waiting, if any. */
  cancel() {
    window.clearTimeout(this.timer);
  }
}
