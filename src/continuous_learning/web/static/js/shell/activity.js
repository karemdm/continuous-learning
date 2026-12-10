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
 * Say what a row says about the job: its kind and, when the job names the step it is in, that step.
 * @param {{kind: string, progress?: {phase?: string|null}}} job - the job of the API.
 * @returns {string} "kind · phase", or only the kind when the phase is unknown or says the same.
 */
function rowLabel(job) {
  const kindKey = `ui.activity.kind.${job.kind}`;
  const kindText = t(kindKey);
  const kind = kindText === kindKey ? job.kind : kindText;
  const phase = job.progress?.phase;
  if (!phase) {
    return kind;
  }
  const phaseKey = `ui.activity.phase.${phase}`;
  const phaseText = t(phaseKey);
  return phaseText === phaseKey || phaseText === kind ? kind : `${kind} \u00b7 ${phaseText}`;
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
        el("span", { class: "activity-kind", text: rowLabel(job) }),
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
