/**
 * The work of click-to-segment: preparing the image, following the job, decoding the prompts and clearing them.
 * @module components/shapes/sam-job
 */

import { errorText, quietly } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { componentInstallBox, componentName } from "../components-available.js";
import { ENDED, POLL_MS, SLOW_MS } from "./sam-config.js";
import { decodeBody } from "./sam-helpers.js";
import { active, paint, paintEngines } from "./sam-paint.js";

/** The refusal of a network whose component is not installed: the strip names it and offers to install it. */
const NEEDS_COMPONENT = "component_not_installed";

/**
 * Ask the server to prepare the image on screen (and the next one), and follow the encoder until it is done.
 * @param {Object} s - the state of the editor.
 * @param {boolean} consent - the person agreed to download the weights.
 * @returns {Promise<void>} resolves when the answer is in.
 */
export async function prepare(s, consent) {
  if (!active(s) || s.imageId === null) {
    return;
  }
  const target = s.imageId;
  if (s.ready.has(target)) {
    s.status = "ready";
    paint(s);
    return;
  }
  s.status = "preparing";
  s.failure = null;
  s.downloading = consent;
  paint(s);
  let answer;
  try {
    answer = await s.service.prepare([target, ...(s.nextId && !s.ready.has(s.nextId) ? [s.nextId] : [])], consent, s.engine);
  } catch (error) {
    if (s.imageId !== target) {
      return;
    }
    if (error?.code === "weights_consent_required" && !consent) {
      s.status = "idle";
      paint(s);  // nothing is computed while the download question is open: no spinner behind it
      if (await s.service.consent(error)) {
        prepare(s, true);
        return;
      }
    }
    fail(s, error);
    return;
  }
  if (s.imageId !== target) {
    dropStale(s, answer.job);
    return;
  }
  s.seconds = answer.encode_seconds ?? null;
  for (const [id, done] of Object.entries(answer.ready ?? {})) {
    if (done) {
      s.ready.add(id);
    }
  }
  s.job = answer.job ?? null;
  if (s.ready.has(target)) {
    s.status = "ready";
    s.job = null;
    paint(s);
    decode(s);
    return;
  }
  paint(s);
  follow(s, target);
}

/**
 * Ask about the encoder job again after a moment.
 * @param {Object} s - the state of the editor.
 * @param {string} target - the image it prepares.
 */
function follow(s, target) {
  window.clearTimeout(s.pollTimer);
  s.pollTimer = window.setTimeout(() => poll(s, target), POLL_MS);
}

/**
 * Ask the server how the encoder job is doing and act on the answer: follow it again, prepare the image or fail.
 * @param {Object} s - the state of the editor.
 * @param {string} target - the image it prepares.
 */
async function poll(s, target) {
  if (s.imageId !== target || s.job === null || !active(s)) {
    return;
  }
  let now;
  try {
    now = await s.service.job(s.job.id);
  } catch (error) {
    fail(s, error);
    return;
  }
  if (s.imageId !== target) {
    return;
  }
  if (!ENDED.has(now.state)) {
    s.job = now;  // its place in the queue changes while it waits
    paint(s);
    follow(s, target);
    return;
  }
  s.job = null;
  if (now.state === "done") {
    prepare(s, false);  // the cache answers: ready, or one more job when the next image was not in this one
    return;
  }
  s.status = now.state === "cancelled" ? "idle" : "failed";
  s.failure = now.state === "cancelled" ? null : t("ui.sam.failed");
  paint(s);
}

/**
 * Say which component the network needs, with its Install button in the strip (no Try again: trying cannot help).
 * @param {Object} s - the state of the editor.
 * @param {string} extra - the component that is not installed.
 */
function offerInstall(s, extra) {
  s.status = "missing";
  s.failure = t("ui.sam.needs_component", { name: componentName(extra) });
  s.installSlot.replaceChildren();
  paint(s);
  componentInstallBox(extra, { onInstalled: () => afterInstall(s) }).then((box) => box && s.status === "missing" && s.installSlot.replaceChildren(box));
}

/**
 * Prepare the image again once the component is installed, and mark the networks that are installed now.
 * @param {Object} s - the state of the editor.
 */
function afterInstall(s) {
  s.status = "idle";
  s.failure = null;
  s.installSlot.replaceChildren();
  if (s.service.engines) {
    quietly(s.service.engines().then((list) => repaintEngines(s, list)));
  }
  prepare(s, false);
}

/**
 * Draw the picker again with the networks the server lists now.
 * @param {Object} s - the state of the editor.
 * @param {Array<Object>|null} list - the networks.
 */
function repaintEngines(s, list) {
  s.engines = list ?? s.engines;
  paintEngines(s);
}

/**
 * Show that the image could not be prepared or decoded.
 * @param {Object} s - the state of the editor.
 * @param {Object} error - the refusal of the API.
 */
function fail(s, error) {
  s.job = null;
  if (error?.code === NEEDS_COMPONENT && error.params?.extra) {
    offerInstall(s, String(error.params.extra));
    return;
  }
  s.status = "failed";
  s.failure = error?.code ? `${t("ui.sam.failed")} ${errorText(error)}` : t("ui.sam.failed");
  paint(s);
}

/**
 * Stop an encoder job that does not encode the image on screen (the person moved to another image before it
 * ended): left queued, it would make the image on screen wait behind it.
 * @param {Object} s - the state of the editor.
 * @param {Object|null|undefined} job - the job, as the server gives it (`params.images` lists its images).
 */
export function dropStale(s, job) {
  if (!job || ENDED.has(job.state) || (job.params?.images ?? "").split(",").includes(s.imageId)) {
    return;
  }
  quietly(s.service.cancel(job.id));
}

/**
 * Stop the encoder of the image on screen (Cancel of the pill); the points stay.
 * @param {Object} s - the state of the editor.
 */
export async function cancelJob(s) {
  const running = s.job;
  s.job = null;
  window.clearTimeout(s.pollTimer);
  s.status = "idle";
  paint(s);
  if (running) {
    await quietly(s.service.cancel(running.id));
  }
}

/**
 * Turn the prompts into candidates (when the image is ready and there is a prompt).
 * @param {Object} s - the state of the editor.
 * @returns {Promise<void>} resolves when the answer is in.
 */
export async function decode(s) {
  if (s.status !== "ready" || (s.points.length === 0 && s.box === null)) {
    s.slow = false;
    s.candidates = [];
    paint(s);
    return;
  }
  const mine = (s.asked += 1);
  const target = s.imageId;
  const late = setTimeout(() => {
    if (mine === s.asked) {
      s.slow = true;
      paint(s);
    }
  }, SLOW_MS);
  let answer;
  try {
    answer = await s.service.decode(decodeBody(target, s.points, s.box, s.engine));
  } catch (error) {
    clearTimeout(late);
    if (mine !== s.asked || s.imageId !== target) {
      return;
    }
    s.slow = false;
    if (error?.code === "sam_not_prepared") {
      s.ready.delete(target);
      prepare(s, false);
      return;
    }
    s.failure = error?.code ? `${t("ui.sam.decode_failed")} ${errorText(error)}` : t("ui.sam.decode_failed");
    s.candidates = [];
    paint(s);
    return;
  }
  clearTimeout(late);
  s.decoded = true;
  const read = await Promise.all((answer.candidates ?? []).map(async (item) => ({ area: item.area, png: item.png, bits: await s.layer.decode(`data:image/png;base64,${item.png}`) })));
  if (mine !== s.asked || s.imageId !== target) {
    return;
  }
  s.slow = false;
  s.failure = null;
  s.candidates = read.filter((item) => item.bits);
  s.best = answer.best ?? null;
  s.chosen = s.best !== null && s.best < s.candidates.length ? s.best : s.candidates.length - 1;
  s.chosen = Math.max(0, s.chosen);
  paint(s);
}

/**
 * Forget the prompts and the candidates; the next tap adds again.
 * @param {Object} s - the state of the editor.
 */
export function clearPrompts(s) {
  s.points = [];
  s.negative = false;
  s.box = null;
  s.candidates = [];
  s.best = null;
  s.chosen = 0;
  s.gesture = null;
  s.asked += 1;
  s.slow = false;
  if (s.status === "ready") {
    s.failure = null;
  }
  paint(s);
}

/**
 * Drop the prompts (Esc).
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when there was something to drop.
 */
export function discard(s) {
  if (s.points.length === 0 && s.box === null && s.gesture === null) {
    return false;
  }
  clearPrompts(s);
  s.host.say("ui.sam.discarded", {});
  return true;
}

/**
 * Add a prompt and decode again (none while the network is not installed: the strip says so and offers Install).
 * @param {Object} s - the state of the editor.
 * @param {Object} change - `{point, positive}` or `{box}`.
 */
export function addPrompt(s, change) {
  if (s.status === "missing") {
    return;
  }
  if (change.box) {
    s.box = change.box;
  } else {
    s.points = [...s.points, change];
    s.fresh = true;
  }
  if (s.status === "idle" || s.status === "failed") {
    prepare(s, false);
  }
  paint(s);
  decode(s);
}
