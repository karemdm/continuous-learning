/**
 * Follow a track with SAM 2.1 from the frame on screen: the object of the track on this frame (a box, a polygon or a
 * mask a person drew) is followed through the next or the previous frames of its video by a job of the server
 * (`POST .../videos/{video}/tracks/{track}/propagate`), which stops before the next keyframe of the track or where the
 * object is lost. What it puts on those frames is held like a box filled between keyframes: it never teaches until a
 * person edits it or confirms it. The weights download only after the person agrees, as for click-to-segment.
 * @module components/boxes/box-track-follow
 */

import { ApiError, api, codeText, errorText, quietly } from "../../shell/api.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { typePath } from "../../shell/types.js";
import { componentName } from "../components-available.js";
import { ENDED, POLL_MS } from "../shapes/sam-config.js";
import { FOLLOW_FRAMES, showTrack } from "./box-track-panel.js";

/** The refusal of a follow whose component is not installed. */
const NEEDS_COMPONENT = "component_not_installed";
/** The refusal that asks the person to agree to download the weights. */
const NEEDS_CONSENT = "weights_consent_required";

/**
 * Say how a follow is doing.
 * @param {{done: number, total: number, unit: string}|null|undefined} progress - the progress of the job.
 * @returns {string} the line under the buttons.
 */
export function followProgress(progress) {
  if (progress?.unit === "bytes") {
    return t("ui.boxes.track.follow_download");
  }
  if (!progress || progress.total <= 0) {
    return t("ui.boxes.track.follow_waiting");
  }
  return t("ui.boxes.track.follow_progress", { done: formatNumber(progress.done), total: formatNumber(progress.total) });
}

/**
 * Say what a follow did, and that it stopped at the most frames one follow takes (the person presses it again from the
 * last frame to go on).
 * @param {{frames: number, written: number, skipped: number, failed: number, lost: boolean}} done - the result of the
 *   job (`frames`: the frames it went through).
 * @returns {string} the sentence of the toast.
 */
export function followReport(done) {
  const written = done.written ?? 0;
  const parts = [t("ui.boxes.track.followed", { count: written, shown: formatNumber(written) })];
  if (done.lost) {
    parts.push(t("ui.boxes.track.follow_lost"));
  } else if ((done.frames ?? 0) >= FOLLOW_FRAMES) {
    parts.push(t("ui.boxes.track.follow_limit", { count: FOLLOW_FRAMES, shown: formatNumber(FOLLOW_FRAMES) }));
  }
  if (done.skipped > 0) {
    parts.push(t("ui.boxes.track.skipped", { count: done.skipped, shown: formatNumber(done.skipped) }));
  }
  if (done.failed > 0) {
    parts.push(t("ui.boxes.track.failed", { count: done.failed, shown: formatNumber(done.failed) }));
  }
  return parts.join(" ");
}

/**
 * Follow a track from the frame on screen: save its edits, start the job (asking to download the weights when they are
 * not there yet), show its progress with Cancel, then show the frames it wrote.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {number} track - the track.
 * @param {string} direction - `forward` or `backward`.
 * @returns {Promise<void>} resolves once the job ended and the screen shows it.
 */
export async function followTrack(s, track, direction) {
  const image = s.queue.current();
  if (!image?.video) {
    return;
  }
  s.tracks.busy(true);
  try {
    await s.session.flush();
    const job = await startFollow(s, image, track, direction);
    if (job) {
      const ended = await watchFollow(s, job);
      await endFollow(s, image, ended);
    }
  } catch (error) {
    showToast(error instanceof ApiError ? errorText(error) : t("ui.boxes.track.follow_failed"), { kind: "error" });
  } finally {
    s.tracks.progress(null);
    s.tracks.busy(false);
  }
}

/**
 * Ask the server to follow the track, once more with the consent of the person when the weights must download.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} image - the frame on screen.
 * @param {number} track - the track.
 * @param {string} direction - `forward` or `backward`.
 * @returns {Promise<Object|null>} the job, or null when the person said no or the component is not installed.
 */
async function startFollow(s, image, track, direction) {
  const path = `${typePath(s.project.id, s.project.type)}/videos/${encodeURIComponent(image.video.id)}/tracks/${track}/propagate`;
  const body = { image_id: image.id, direction, frames: FOLLOW_FRAMES, consent: false };
  try {
    return await api(path, { method: "POST", body, quiet: true });
  } catch (error) {
    if (error instanceof ApiError && error.code === NEEDS_CONSENT) {
      return (await s.follow.consent(error, "ui.sam.consent_follow")) ? api(path, { method: "POST", body: { ...body, consent: true }, quiet: true }) : null;
    }
    if (error instanceof ApiError && error.code === NEEDS_COMPONENT && error.params?.extra) {
      showToast(t("ui.sam.needs_component", { name: componentName(String(error.params.extra)) }), { kind: "error" });
      return null;
    }
    throw error;
  }
}

/**
 * Show the progress of the job until it ends; Cancel stops it (nothing is written then).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} job - the job, as the server gives it.
 * @returns {Promise<Object>} the job once it ended.
 */
async function watchFollow(s, job) {
  let now = job;
  const stop = () => quietly(api(`/api/jobs/${encodeURIComponent(job.id)}/cancel`, { method: "POST", quiet: true }));
  while (!ENDED.has(now.state)) {
    s.tracks.progress(followProgress(now.progress), stop);
    await new Promise((resolve) => window.setTimeout(resolve, POLL_MS));
    now = await api(`/api/jobs/${encodeURIComponent(job.id)}`, { quiet: true });
  }
  return now;
}

/**
 * Say how the job ended and show the frames it wrote: the image on screen, the list, the ruler and the counts.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} image - the frame the follow started from.
 * @param {Object} job - the job once it ended.
 * @returns {Promise<void>} resolves once the screen shows them.
 */
async function endFollow(s, image, job) {
  if (job.state === "cancelled" || job.result?.cancelled) {
    showToast(t("ui.boxes.track.follow_cancelled"), { kind: "info" });
    return;
  }
  if (job.state !== "done") {
    const why = job.error_code ? ` ${codeText(job.error_code, job.error_params ?? {})}` : "";
    showToast(`${t("ui.boxes.track.follow_failed")}${why}`, { kind: "error" });
    return;
  }
  const done = job.result ?? {};
  showToast(followReport(done), { kind: done.failed > 0 ? "error" : done.written > 0 ? "ok" : "info" });
  if (done.changed > 0) {
    await showTrack(s, image);  // nothing to read again when no frame changed
  }
}
