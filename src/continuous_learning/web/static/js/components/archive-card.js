/**
 * The card of an export or an import of a whole project on the Projects page: progress while it runs (with a
 * Cancel that says its consequence), then a strip of one line. An export says the file it wrote; an import says
 * the name of the new project, with Open project, and a note when the file had no images. Details opens what was
 * written or restored and what was left out, by reason. A refusal or a damaged file says why and that nothing was
 * left. The card is built once and updated in place, so the focus stays on Cancel while the numbers move.
 * @module components/archive-card
 */

import { ApiError, api, codeText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { FINISHED_STATES } from "../shell/poll.js";

/** The kinds of job this card follows. */
export const ARCHIVE_KINDS = ["export_project", "import_project"];
/** The text of each count of the manifest, in the order they are written. */
const COUNT_TEXT = {
  images: "ui.archive.count.images",
  classes: "ui.archive.count.classes",
  labels: "ui.archive.count.labels",
  references: "ui.archive.count.references",
  tags: "ui.archive.count.tags",
  snapshots: "ui.archive.count.snapshots",
  versions: "ui.archive.count.versions",
  runs: "ui.archive.count.runs",
};
/** The text of each reason a file was left out (an unknown reason is not written). */
const SKIP_TEXT = {
  cache: "ui.archive.skip.cache",
  embeddings: "ui.archive.skip.embeddings",
  log: "ui.archive.skip.log",
  unfinished: "ui.archive.skip.unfinished",
  weights: "ui.archive.skip.weights",
  unknown: "ui.archive.skip.unknown",
  damaged: "ui.archive.skip.damaged",
  image_missing: "ui.archive.skip.image_missing",
  images_missing: "ui.archive.skip.images_missing",
  weights_missing: "ui.archive.skip.weights_missing",
};
/** The title of each phase of an import. */
const PHASE_TEXT = { check: "ui.archive.card.phase.check", project: "ui.archive.card.phase.project", images: "ui.archive.card.phase.images" };

/**
 * Find the archive job that should be on screen: one still running, else the newest that ended.
 * @returns {Promise<Object|null>} the job as the API gives it, or null.
 */
export async function findArchiveJob() {
  try {
    const { jobs } = await api("/api/jobs", { quiet: true });
    const archives = jobs.filter((job) => ARCHIVE_KINDS.includes(job.kind));
    return archives.find((job) => !FINISHED_STATES.includes(job.state)) ?? archives[0] ?? null;
  } catch (error) {
    return null;
  }
}

/**
 * Ask a job to cancel (a job that already ended is not an error).
 * @param {string} jobId - the job id.
 * @returns {Promise<void>} resolves when the request was answered.
 */
export async function cancelArchive(jobId) {
  try {
    await api(`/api/jobs/${jobId}/cancel`, { method: "POST", quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 409) {
      throw error;
    }
  }
}

/**
 * Write counts as one sentence.
 * @param {Object} counts - counts by key.
 * @param {Object<string, string>} texts - the text of each key, in the order to write them.
 * @returns {string} for example "12 images, 3 classes", or "" when every count is 0.
 */
function countsText(counts, texts) {
  return Object.keys(texts).filter((key) => (counts?.[key] ?? 0) > 0).map((key) => t(texts[key], { count: counts[key] })).join(", ");
}

/**
 * Build one block of the details: a title and a sentence.
 * @param {string} title - the title.
 * @param {string} text - the sentence ("" leaves the block out).
 * @returns {HTMLElement|null} the block.
 */
function detail(title, text) {
  return text ? el("p", { class: "report-note" }, el("strong", { text: `${title}: ` }), el("span", { text })) : null;
}

/**
 * Tell how an ended job ended.
 * @param {Object} job - the job.
 * @returns {{failed: boolean, cancelled: boolean, exported: boolean}} the facts the strip needs.
 */
function outcome(job) {
  const failed = job.state === "failed";
  const cancelled = !failed && (job.state === "cancelled" || Object.keys(job.result ?? {}).length === 0);
  return { failed, cancelled, exported: job.kind === "export_project" };
}

/**
 * Pick the title of an ended job.
 * @param {Object} job - the job.
 * @returns {string} the translated title.
 */
function endedTitle(job) {
  const { failed, cancelled, exported } = outcome(job);
  if (failed) {
    return t(exported ? "ui.archive.card.export_failed" : "ui.archive.card.import_failed");
  }
  if (cancelled) {
    return t(exported ? "ui.archive.card.export_cancelled" : "ui.archive.card.import_cancelled");
  }
  return exported ? t("ui.archive.card.exported", { file: job.result.file }) : t("ui.archive.card.imported", { name: job.result.name });
}

/**
 * Build the details of an ended job: what was written or restored and what was left out, or why it stopped.
 * @param {Object} job - the job.
 * @returns {HTMLElement} the details (hidden unless the job stopped).
 */
function endedDetails(job) {
  const { failed, cancelled, exported } = outcome(job);
  const more = el("div", { class: "report-more", id: "archive-more", hidden: !(failed || cancelled) });
  const nothing = el("p", { class: "report-note", text: t(exported ? "ui.archive.card.export_nothing" : "ui.archive.card.import_nothing") });
  if (failed) {
    const code = job.error_code ?? "unknown";
    // the texts of a refused archive already say that nothing was imported
    more.append(...[el("p", { class: "report-note", text: codeText(code, job.error_params ?? {}) }), code.startsWith("archive_") ? null : nothing].filter(Boolean));
    return more;
  }
  if (cancelled) {
    more.append(nothing);
    return more;
  }
  const result = job.result;
  more.append(
    ...[
      detail(t(exported ? "ui.archive.card.written" : "ui.archive.card.restored"), countsText(exported ? result.counts : result.restored, COUNT_TEXT)),
      detail(t(exported ? "ui.archive.card.left_out" : "ui.archive.card.skipped"), countsText(result.skipped, SKIP_TEXT)),
    ].filter(Boolean),
  );
  return more;
}

/**
 * Show or hide the details.
 * @param {HTMLElement} more - the details.
 * @param {HTMLButtonElement} toggle - the Details button.
 */
function flipDetails(more, toggle) {
  more.hidden = !more.hidden;
  toggle.setAttribute("aria-expanded", String(!more.hidden));
}

/**
 * Build the line under the title of an ended job: the folder of an export, or the note of an import from a file
 * without images (how many images the new project misses, or that the app already had them).
 * @param {Object} s - the state of the card.
 * @param {Object} job - the job.
 * @returns {HTMLElement|null} the line.
 */
function endedLine(s, job) {
  const { failed, cancelled, exported } = outcome(job);
  if (failed || cancelled) {
    return null;
  }
  if (exported) {
    const folder = s.folder();
    return folder ? el("p", { class: "archive-folder", title: folder }, el("span", { class: "muted", text: `${t("ui.archive.card.folder")} ` }), el("code", { text: folder })) : null;
  }
  if (job.params.images) {
    return null;
  }
  const missing = job.result.skipped?.images_missing ?? 0;
  return el("p", { class: "archive-no-images", text: missing > 0 ? t("ui.archive.card.no_images", { count: missing }) : t("ui.archive.card.no_images_here") });
}

/**
 * Draw a job that ended.
 * @param {Object} s - the state of the card.
 * @param {Object} job - the job.
 * @returns {HTMLElement[]} the content.
 */
function paintEnded(s, job) {
  s.liveBar = null;
  s.liveLine = null;
  const { failed, cancelled, exported } = outcome(job);
  const plain = !(failed || cancelled);
  const more = endedDetails(job);
  const toggle = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-expanded": String(!more.hidden), "aria-controls": "archive-more", text: t("ui.data.report.details") });
  toggle.addEventListener("click", () => flipDetails(more, toggle));
  const open = plain && !exported ? el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.archive.card.open"), onclick: () => s.onOpen(job.result.project) }) : null;
  const hide = el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: () => s.onDismiss(job.id) }, icon("close"), el("span", { class: "report-dismiss-text", text: t("ui.archive.card.hide") }));
  const head = el(
    "div",
    { class: "report-head" },
    el("span", { class: "report-icon", "aria-hidden": "true" }, icon(plain ? "check" : "warning")),
    el("div", { class: "report-text" }, el("h2", { class: "archive-title", text: endedTitle(job) }), endedLine(s, job)),
    el("div", { class: "report-actions" }, open, plain ? toggle : null, hide),
  );
  return [head, more];
}

/**
 * Pick the title of a running job.
 * @param {Object} s - the state of the card.
 * @param {Object} job - the job.
 * @returns {string} the translated title.
 */
function runningTitle(s, job) {
  const exported = job.kind === "export_project";
  if (s.cancelling) {
    return t("ui.archive.card.cancelling");
  }
  if (job.state === "queued") {
    return t(exported ? "ui.archive.card.export_queued" : "ui.archive.card.import_queued");
  }
  return exported ? t("ui.archive.card.export_running") : t(PHASE_TEXT[job.progress?.phase] ?? PHASE_TEXT.check);
}

/**
 * Move the bar, the numbers and the title of a running job.
 * @param {Object} s - the state of the card.
 * @param {Object} job - the job.
 */
function showNumbers(s, job) {
  const { done = 0, total = 0 } = job.progress ?? {};
  if (total > 0) {
    s.liveBar.value = Math.round((done / total) * 100);
  } else {
    s.liveBar.removeAttribute("value");
  }
  s.liveLine.textContent = total > 0 ? t("ui.archive.card.progress", { done, total, count: total }) : "";
  s.liveTitle.textContent = runningTitle(s, job);
}

/**
 * Draw a running or waiting job.
 * @param {Object} s - the state of the card.
 * @param {Object} job - the job.
 * @returns {HTMLElement[]} the content.
 */
function paintRunning(s, job) {
  const exported = job.kind === "export_project";
  s.liveBar = el("progress", { class: "import-bar", max: "100", "aria-labelledby": "archive-card-title" });
  s.liveLine = el("span", { class: "import-line" });
  s.liveTitle = el("h2", { class: "import-title", id: "archive-card-title" });
  showNumbers(s, job);
  const label = s.cancelling ? t("ui.archive.card.cancelling") : t(exported ? "ui.archive.card.cancel_export" : "ui.archive.card.cancel_import");
  const cancel = el("button", { type: "button", class: "btn btn-secondary", disabled: s.cancelling, onclick: () => s.onCancel(job.id) }, icon("stop"), el("span", { text: label }));
  const source = t(exported ? "ui.archive.card.to" : "ui.archive.card.from", { file: job.params.file ?? "" });
  return [
    el("div", { class: "import-head" }, el("span", { class: "import-icon", "aria-hidden": "true" }, icon(exported ? "download" : "upload")), el("div", { class: "import-text" }, s.liveTitle, el("p", { class: "muted import-source", text: source })), cancel),
    s.liveBar,
    el("div", { class: "import-numbers" }, s.liveLine),
    el("p", { class: "muted import-note", text: t(exported ? "ui.archive.card.cancel_export_note" : "ui.archive.card.cancel_import_note") }),
  ];
}

/**
 * Pick the tone of an ended job.
 * @param {Object} job - the job.
 * @returns {string} "danger", "warn" or "ok".
 */
function toneOf(job) {
  const { failed, cancelled } = outcome(job);
  return failed ? "danger" : cancelled || (job.result?.skipped?.images_missing ?? 0) > 0 ? "warn" : "ok";
}

/**
 * Draw the card for the last job.
 * @param {Object} s - the state of the card.
 */
function paint(s) {
  const { job, element } = s;
  element.hidden = job === null;
  if (job === null) {
    element.replaceChildren();
    return;
  }
  const ended = FINISHED_STATES.includes(job.state);
  const shown = `${ended}:${job.state}:${s.cancelling}:${job.id}`;
  if (!ended && shown === s.signature && s.liveBar !== null) {  // only the numbers moved: keep Cancel (and its focus)
    showNumbers(s, job);
    return;
  }
  s.signature = shown;
  element.className = ended ? `report report-compact report-${toneOf(job)} archive-card` : "import-card archive-card";
  element.replaceChildren(...(ended ? paintEnded(s, job) : paintRunning(s, job)));
}

/**
 * Draw a state of a job (a new job starts without Cancelling).
 * @param {Object} s - the state of the card.
 * @param {Object|null} next - the job, or null to empty the card.
 */
function update(s, next) {
  if (next === null || s.job === null || s.job.id !== next.id) {
    s.cancelling = false;
  }
  s.job = next;
  paint(s);
}

/**
 * Say that the cancel was asked.
 * @param {Object} s - the state of the card.
 */
function markCancelling(s) {
  s.cancelling = true;
  paint(s);
}

/**
 * Build the card.
 * @param {Object} options - what the buttons do.
 * @param {Function} options.onCancel - called with the job id when Cancel is pressed.
 * @param {Function} options.onDismiss - called with the job id when Hide is pressed.
 * @param {Function} options.onOpen - called with the id of the imported project when Open project is pressed.
 * @param {Function} options.folder - gives the folder of the last export ("" when unknown).
 * @returns {{element: HTMLElement, update: Function, markCancelling: Function}} the card; `update(job)` draws a
 *   state (null empties it) and `markCancelling()` says the cancel was asked.
 */
export function createArchiveCard({ onCancel, onDismiss, onOpen, folder }) {
  const element = el("section", { class: "import-card archive-card", id: "archive-card", hidden: true, "aria-live": "polite" });
  const s = { onCancel, onDismiss, onOpen, folder, job: null, cancelling: false, signature: "", liveBar: null, liveLine: null, liveTitle: null, element };
  return { element, update: (next) => update(s, next), markCancelling: () => markCancelling(s) };
}
