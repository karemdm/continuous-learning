/**
 * The learnings of a type (the first page of `GET .../runs`), kept fresh while one runs: the log of a run is
 * rewritten at every step and epoch, so reading the list once a second gives the live chart. The feed polls only while something runs or
 * waits in the queue, or while a screen asked to watch (a training was just queued); with nothing to wait for it stops.
 * @module components/runs-feed
 */

import { api } from "../shell/api.js";
import { pause } from "../shell/poll.js";

const EVERY_MS = 1000;

/**
 * Tell whether a run is still going: running, or waiting in the queue.
 * @param {Object} run - a run (`state`).
 * @returns {boolean} true while the feed has to keep reading.
 */
export function isGoing(run) {
  return run.state === "running" || run.state === "queued";
}

/**
 * Create the feed.
 * @param {Object} options - how it works.
 * @param {string} options.base - the type path (`/api/projects/<id>/types/<type>`).
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @returns {{runs: Function, total: Function, error: Function, refresh: Function, subscribe: Function, watch: Function}}
 *   `runs()` (the last list), `total()` (every run of the type), `error()` (the error of the last reading, or null),
 *   `refresh()` (read now), `subscribe(fn)` (call `fn(runs)` at every reading; returns the function that stops it)
 *   and `watch()` (keep polling until the returned function is called and no run is left running).
 */
export function createRunsFeed({ base, signal }) {
  let runs = [];
  let total = 0;
  let failure = null;
  let looping = false;
  let watching = 0;
  const listeners = new Set();

  /**
   * Read the runs now and tell the listeners.
   * @returns {Promise<Array<Object>>} the runs (the last known ones when the read failed).
   */
  async function refresh() {
    try {
      const page = await api(`${base}/runs`, { quiet: true });
      runs = page.runs;
      total = page.total ?? runs.length;
      failure = null;
    } catch (error) {
      failure = error;
    }
    if (!signal.aborted) {
      for (const listener of listeners) {
        listener(runs);
      }
    }
    return runs;
  }

  /**
   * Poll while a run is running or a screen is watching.
   * @returns {Promise<void>} resolves when there is nothing left to wait for.
   */
  async function loop() {
    if (looping) {
      return;
    }
    looping = true;
    do {
      await refresh();
      await pause(EVERY_MS, signal);
    } while (!signal.aborted && (watching > 0 || runs.some(isGoing)));
    looping = false;
  }

  return {
    runs: () => runs,
    total: () => total,
    error: () => failure,
    refresh: async () => {
      await refresh();
      if (runs.some(isGoing)) {
        loop();
      }
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    watch: () => {
      watching += 1;
      loop();
      return () => {
        watching -= 1;
      };
    },
  };
}
