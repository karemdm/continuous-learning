/**
 * The run of the health check in Curation: it is queued, followed until it ends and found again after a reload, and
 * the panel and the tiles of the checks it measures say where it is meanwhile.
 * @module components/curation/curation-health
 */

import { ApiError } from "../../shell/api.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { FINISHED_STATES, findActiveJob, pollJob } from "../../shell/poll.js";
import { showToast } from "../../shell/toast.js";
import { startHealth } from "./curation-api.js";

const HEALTH_KIND = "curation_health";

/**
 * Say where the health job is: queued, waiting for the jobs before it, or how many images are done.
 * @param {Object} job - the job as the queue gives it (`state`, `progress` and, read by its id, `ahead`).
 * @returns {string} the translated line.
 */
export function healthProgressText(job) {
  const { done = 0, total = 0 } = job.progress ?? {};
  if (job.state === "queued") {
    const ahead = job.ahead ?? 0;
    return ahead > 0 ? t("ui.curation.health_waiting", { count: formatNumber(ahead) }) : t("ui.curation.health_queued");
  }
  return total > 0 ? t("ui.curation.health_progress", { done, total }) : t("ui.curation.health_running");
}

/**
 * Follow a health job, showing it in the tab, and read the tab again when it ends.
 * @param {Object} s - the state of the tab (`healthRun` holds the follow, `healthJob` the job as last read).
 * @param {Object} job - the job to follow.
 * @param {{paint: Function, reload: Function}} hooks - draw the tiles and the panel again; read the tab again.
 * @returns {Promise<void>} resolves when the job ended and the tab is drawn.
 */
function follow(s, job, hooks) {
  s.healthJob = job;
  hooks.paint();
  s.healthRun = pollJob(job.id, (polled) => {
    s.healthJob = FINISHED_STATES.includes(polled.state) ? null : polled;
    hooks.paint();
  }, s.signal)
    .catch(() => null)
    .then(async () => {
      s.healthJob = null;
      s.healthRun = null;
      if (!s.signal.aborted) {
        await hooks.reload();
      }
    });
  return s.healthRun;
}

/**
 * Queue the health job (or join the one that runs) and follow it until it ends.
 * @param {Object} s - the state of the tab.
 * @param {{paint: Function, reload: Function}} hooks - see `follow`.
 * @returns {Promise<void>} resolves when the job ended and the tab is drawn.
 */
export async function runHealth(s, hooks) {
  if (s.healthRun) {
    return s.healthRun;
  }
  try {
    const job = await startHealth(s.project.id);
    showToast(healthProgressText(job));
    return await follow(s, job, hooks);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(t("ui.error.network"), { kind: "error" });
    return undefined;
  }
}

/**
 * Follow the health job that already runs, as after a reload or a visit to another screen.
 * @param {Object} s - the state of the tab.
 * @param {{paint: Function, reload: Function}} hooks - see `follow`.
 * @returns {Promise<void>} resolves when no job runs, or when the one that ran ended and the tab is drawn.
 */
export async function attachHealth(s, hooks) {
  const job = s.healthRun ? null : await findActiveJob(s.project.id, (found) => found.kind === HEALTH_KIND);
  if (job !== null && !s.healthRun && !s.signal.aborted) {
    await follow(s, job, hooks);
  }
}
