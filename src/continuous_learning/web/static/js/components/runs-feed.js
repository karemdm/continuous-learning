/**
 * The learnings of a type (the first page of `GET .../runs`), kept fresh while one runs: the log of a run is
 * rewritten at every step and epoch, so reading the list every two seconds gives the live chart. The feed polls only while something runs or
 * waits in the queue, or while a screen asked to watch (a training was just queued); with nothing to wait for it stops.
 * @module components/runs-feed
 */

import { api } from "../shell/api.js";
import { pause } from "../shell/poll.js";

const EVERY_MS = 2000;

/**
 * Tell whether a run is still going: running, or waiting in the queue.
 * @param {Object} run - a run (`state`).
 * @returns {boolean} true while the feed has to keep reading.
 */
export function isGoing(run) {
  return run.state === "running" || run.state === "queued";
}

/**
 * Read the runs now and tell the listeners.
 * @param {Object} feed - the state of the feed: `base`, `signal`, `runs`, `total`, `failure` and `listeners`.
 * @returns {Promise<Array<Object>>} the runs (the last known ones when the read failed).
 */
async function refresh(feed) {
  try {
    const page = await api(`${feed.base}/runs`, { quiet: true });
    feed.runs = page.runs;
    feed.total = page.total ?? feed.runs.length;
    feed.failure = null;
  } catch (error) {
    feed.failure = error;
  }
  if (!feed.signal.aborted) {
    for (const listener of feed.listeners) {
      listener(feed.runs);
    }
  }
  return feed.runs;
}

/**
 * Poll while a run is running or a screen is watching.
 * @param {Object} feed - the state of the feed (see `refresh`), with `looping` and `watching` too.
 * @returns {Promise<void>} resolves when there is nothing left to wait for.
 */
async function loop(feed) {
  if (feed.looping) {
    return;
  }
  feed.looping = true;
  do {
    await refresh(feed);
    await pause(EVERY_MS, feed.signal);
  } while (!feed.signal.aborted && (feed.watching > 0 || feed.runs.some(isGoing)));
  feed.looping = false;
}

/**
 * Read now, and keep polling when a run is going.
 * @param {Object} feed - the state of the feed.
 * @returns {Promise<void>} resolves when the first reading is done.
 */
async function refreshAndFollow(feed) {
  await refresh(feed);
  if (feed.runs.some(isGoing)) {
    loop(feed);
  }
}

/**
 * Add a listener of the readings.
 * @param {Object} feed - the state of the feed.
 * @param {Function} listener - called with the runs at every reading.
 * @returns {Function} stops the listener.
 */
function subscribe(feed, listener) {
  feed.listeners.add(listener);
  return () => feed.listeners.delete(listener);
}

/**
 * Ask the feed to keep polling.
 * @param {Object} feed - the state of the feed.
 * @returns {Function} releases the request.
 */
function watch(feed) {
  feed.watching += 1;
  loop(feed);
  return () => {
    feed.watching -= 1;
  };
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
  const feed = { base, signal, runs: [], total: 0, failure: null, looping: false, watching: 0, listeners: new Set() };
  return {
    runs: () => feed.runs,
    total: () => feed.total,
    error: () => feed.failure,
    refresh: () => refreshAndFollow(feed),
    subscribe: (listener) => subscribe(feed, listener),
    watch: () => watch(feed),
  };
}
