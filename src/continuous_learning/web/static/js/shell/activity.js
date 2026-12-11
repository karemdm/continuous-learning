/**
 * The activity button of the top bar: how many jobs of the queue are running or waiting, and a short list of them
 * (what and which step, which project, how far in that step). It asks `GET /api/jobs` every few seconds while the
 * page is visible; a failed request is ignored, the next one tries again.
 * @module shell/activity
 */

import { createPopover } from "../components/popover.js";
import { api } from "./api.js";
import { el } from "./dom.js";
import { t } from "./i18n.js";

const EVERY_MS = 3000;
const ACTIVE = ["queued", "running"];
const MAX_ROWS = 8;

/** @type {Array<Object>} the running and waiting jobs, as the API gave them */
let jobs = [];
/** @type {Map<string, string>} the name of each project seen, so a row says the name and not the id */
const names = new Map();

/**
 * Pick the jobs that are not finished.
 * @param {Array<{state: string}>} all - the jobs of the API.
 * @returns {Array<Object>} the running ones first, then the waiting ones.
 */
function activeJobs(all) {
  return all.filter((job) => ACTIVE.includes(job.state)).sort((a, b) => ACTIVE.indexOf(b.state) - ACTIVE.indexOf(a.state));
}

/**
 * Give the name of the job as the person knows it. Learning first prepares the images in a job of its own that
 * carries the learning it is for (`learn_type`): the row names that learning, not the preparation.
 * @param {{kind: string, params?: Object}} job - the job of the API.
 * @returns {string} the translated kind, or the kind itself when it has no text.
 */
function jobName(job) {
  const kind = job.kind === "ml_embed" && job.params?.learn_type ? "learn_and_suggest" : job.kind;
  const kindKey = `ui.activity.kind.${kind}`;
  const kindText = t(kindKey);
  return kindText === kindKey ? kind : kindText;
}

/**
 * Say the step the job is in, as a secondary detail of its row.
 * @param {{kind: string, params?: Object, progress?: {phase?: string|null}}} job - the job of the API.
 * @returns {string} the step ("Downloading the model weights"), or "" when the job names none, the text is unknown
 *   or it only repeats the name.
 */
function rowPhase(job) {
  const phase = job.progress?.phase;
  if (!phase) {
    return "";
  }
  const phaseKey = `ui.activity.phase.${phase}`;
  const phaseText = t(phaseKey);
  return phaseText === phaseKey || phaseText === jobName(job) ? "" : phaseText;
}

/**
 * Draw the count on the button and the list in the panel.
 */
function drawActivity() {
  const button = document.getElementById("activity-button");
  const count = document.getElementById("activity-count");
  button.dataset.state = jobs.length > 0 ? "busy" : "idle";
  count.hidden = jobs.length === 0;
  count.textContent = String(jobs.length);
  button.setAttribute("title", t("ui.activity.running", { count: jobs.length }));
  const list = document.getElementById("activity-list");
  if (jobs.length === 0) {
    list.replaceChildren(el("li", { class: "menu-empty muted", text: t("ui.activity.none") }));
    return;
  }
  list.replaceChildren(
    ...jobs.slice(0, MAX_ROWS).map((job) => {
      const percent = job.progress?.total > 0 ? Math.round((100 * job.progress.done) / job.progress.total) : null;
      return el(
        "li",
        { class: "activity-row" },
        el("span", { class: "activity-kind" }, jobName(job), rowPhase(job) ? el("span", { class: "activity-phase muted", text: rowPhase(job) }) : null, job.resumed > 0 ? el("span", { class: "activity-phase muted", text: t("ui.activity.restarted") }) : null),
        el("span", { class: "activity-project muted", text: names.get(job.project) ?? job.project ?? "" }),
        el("span", { class: "activity-state muted", text: job.state === "queued" ? t("ui.activity.waiting") : percent === null ? "" : `${percent}%` }),
      );
    }),
  );
}

/**
 * Read the queue once and draw it.
 * @returns {Promise<void>} resolves when drawn (a failed read leaves what was drawn).
 */
async function refreshActivity() {
  try {
    jobs = activeJobs((await api("/api/jobs", { quiet: true })).jobs);
    if (jobs.some((job) => job.project && !names.has(job.project))) {
      for (const project of (await api("/api/projects", { quiet: true })).projects) {
        names.set(project.id, project.name);
      }
    }
  } catch (error) {
    return;
  }
  drawActivity();
}

/**
 * Start the button: the panel and the polling while the page is visible.
 */
export function initActivity() {
  createPopover({
    wrapper: document.getElementById("activity"),
    button: document.getElementById("activity-button"),
    panel: document.getElementById("activity-panel"),
    onOpen: () => {
      drawActivity();
      refreshActivity();
    },
  });
  let timer = null;
  const tick = () => {
    if (document.visibilityState === "visible") {
      refreshActivity();
    }
  };
  document.addEventListener("visibilitychange", tick);
  timer = window.setInterval(tick, EVERY_MS);
  window.addEventListener("pagehide", () => window.clearInterval(timer), { once: true });
  tick();
  drawActivity();
}
