/**
 * The card of an export: progress while it runs (with a Cancel that says its consequence) and, when it ends,
 * the folder it wrote and the counts. A cancelled export says that nothing was left in the folder; a failed one
 * says why (the server removes what it had written). The card is built once and updated in place.
 * @module components/export-card
 */

import { ApiError, api, codeText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDate, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { FINISHED_STATES, pollJob } from "../shell/poll.js";
import { showToast } from "../shell/toast.js";

/** The kind of job this card follows. */
export const EXPORT_KIND = "export_dataset";
const LAYOUT_TEXT = { folders: "ui.export.layout.folders", csv: "ui.export.layout.csv", coco: "ui.export.layout.coco", yolo: "ui.export.layout.yolo", cvat: "ui.export.layout.cvat" };

/**
 * Find the export of a project that should be on screen: one still running, else the newest that ended.
 * @param {string} projectId - the project id.
 * @returns {Promise<{running: Object|null, last: Object|null}>} the jobs as the API gives them.
 */
export async function findExports(projectId) {
  const { jobs } = await api(`/api/jobs?project=${encodeURIComponent(projectId)}`, { quiet: true });
  const exports = jobs.filter((job) => job.kind === EXPORT_KIND);
  return {
    running: exports.find((job) => !FINISHED_STATES.includes(job.state)) ?? null,
    last: exports.find((job) => FINISHED_STATES.includes(job.state)) ?? null,
  };
}

/**
 * Ask a job to cancel (a job that already ended is not an error).
 * @param {string} jobId - the job id.
 * @returns {Promise<void>} resolves when the request was answered.
 */
export async function cancelExport(jobId) {
  try {
    await api(`/api/jobs/${jobId}/cancel`, { method: "POST", quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 409) {
      throw error;
    }
  }
}

/**
 * Follow an export until it ends, drawing every state in the card.
 * @param {Object} job - the job as the API gave it.
 * @param {{update: Function}} card - the card.
 * @param {AbortSignal} signal - aborting it stops the following.
 * @returns {Promise<Object|null>} the finished job, or null when the signal stopped first.
 */
export function followExport(job, card, signal) {
  card.update(job);
  return pollJob(job.id, (current) => card.update(current), signal);
}

/**
 * Build one number of the result.
 * @param {number} value - the count.
 * @param {string} label - what it counts.
 * @returns {HTMLElement} the list item.
 */
function figure(value, label) {
  return el("li", { class: "figure figure-ok" }, el("strong", { class: "figure-value", text: formatNumber(value) }), el("span", { class: "figure-label", text: label }));
}

/**
 * Build the card.
 * @param {Object} options - what the buttons do.
 * @param {Function} options.onCancel - called with the job id when Cancel is pressed.
 * @param {Function} options.onDismiss - called with the job id when "Hide" is pressed.
 * @returns {{element: HTMLElement, update: Function, refresh: Function, hide: Function}} the card; `update(job)` draws a
 *   state, `refresh()` draws the last one again (after a language change) and `hide()` empties it.
 */
export function createExportCard({ onCancel, onDismiss }) {
  let job = null;
  let cancelling = false;
  let signature = "";
  let liveBar = null;
  let liveLine = null;
  const element = el("section", { class: "import-card export-card", hidden: true, "aria-live": "polite" });

  /**
   * Draw the card for the last job.
   */
  function paint() {
    if (job === null) {
      element.hidden = true;
      element.replaceChildren();
      return;
    }
    element.hidden = false;
    const ended = FINISHED_STATES.includes(job.state);
    const shown = `${ended}:${job.state}:${cancelling}:${job.id}`;
    if (!ended && shown === signature && liveBar !== null) {  // only the numbers moved: keep the Cancel button (and its focus)
      showNumbers(job);
      return;
    }
    signature = shown;
    element.className = `import-card export-card ${ended ? `export-${job.state}` : ""}`;
    element.replaceChildren(...(ended ? paintEnded(job) : paintRunning(job)));
  }

  /**
   * Move the bar and the numbers of a running export.
   * @param {Object} current - the job.
   */
  function showNumbers(current) {
    const { done, total } = current.progress;
    if (total > 0) {
      liveBar.value = Math.round((done / total) * 100);
    }
    liveLine.textContent = total > 0 ? t("ui.data.import.progress", { done, total, count: total }) : "";
  }

  /**
   * Draw a running or waiting export.
   * @param {Object} current - the job.
   * @returns {HTMLElement[]} the content.
   */
  function paintRunning(current) {
    const bar = el("progress", { class: "import-bar", max: "100" });
    const line = el("span", { class: "import-line" });
    liveBar = bar;
    liveLine = line;
    showNumbers(current);
    const title = cancelling ? t("ui.export.card.cancelling") : current.state === "queued" ? t("ui.export.card.queued") : t("ui.export.card.running");
    const cancel = el("button", { type: "button", class: "btn btn-secondary", disabled: cancelling, onclick: () => onCancel(current.id) }, icon("stop"), el("span", { text: cancelling ? t("ui.export.card.cancelling") : t("ui.export.card.cancel") }));
    return [
      el("div", { class: "import-head" }, el("span", { class: "import-icon", "aria-hidden": "true" }, icon("upload")), el("div", { class: "import-text" }, el("h2", { class: "import-title", text: title }), el("p", { class: "muted import-source", text: t("ui.export.card.to", { folder: current.params.folder ?? "" }) })), cancel),
      bar,
      el("div", { class: "import-numbers" }, line),
      el("p", { class: "muted import-note", text: t("ui.export.card.cancel_note") }),
    ];
  }

  /**
   * Draw an export that ended.
   * @param {Object} ended - the job.
   * @returns {HTMLElement[]} the content.
   */
  function paintEnded(ended) {
    liveBar = null;
    liveLine = null;
    const result = ended.result ?? {};
    const counts = result.counts ?? {};
    const cancelled = ended.state === "cancelled" || result.cancelled === true;
    const failed = ended.state === "failed";
    const title = failed ? t("ui.export.card.failed") : cancelled ? t("ui.export.card.cancelled") : t("ui.export.card.done");
    const folder = result.folder ?? ended.params.folder ?? "";
    const hide = el("button", { type: "button", class: "btn btn-secondary", onclick: () => onDismiss(ended.id) }, icon("close"), el("span", { text: t("ui.export.card.dismiss") }));
    const copy = el("button", {
      type: "button",
      class: "btn btn-tertiary",
      text: t("ui.export.card.copy"),
      onclick: () => navigator.clipboard?.writeText(folder).then(() => showToast(t("ui.export.card.copied"), { kind: "ok" }), () => undefined),
    });
    const lines = [
      el("div", { class: "import-head" }, el("span", { class: "import-icon", "aria-hidden": "true" }, icon(failed || cancelled ? "warning" : "check")), el("div", { class: "import-text" }, el("h2", { class: "import-title", text: title }), el("p", { class: "muted import-source", text: ended.finished ? formatDate(ended.finished) : "" })), hide),
      el("p", { class: "export-folder" }, el("span", { class: "muted", text: `${t("ui.export.card.folder")} ` }), el("code", { text: folder }), " ", copy),
    ];
    if (failed) {
      lines.push(el("p", { class: "report-note", text: `${codeText(ended.error_code ?? "unknown", ended.error_params ?? {})} ${t("ui.export.card.nothing_left")}` }));
      return lines;
    }
    if (cancelled) {
      lines.push(el("p", { class: "report-note", text: t("ui.export.card.nothing_left") }));
      return lines;
    }
    lines.push(
      el(
        "ul",
        { class: "figures" },
        figure(counts.images ?? 0, t("ui.export.card.images", { count: counts.images ?? 0 })),
        ...(counts.boxes === undefined
          ? [
              figure(counts.labeled ?? 0, t("ui.export.card.labeled", { count: counts.labeled ?? 0 })),
              figure(counts.unlabeled ?? 0, t("ui.export.card.unlabeled", { count: counts.unlabeled ?? 0 })),
            ]
          : [
              figure(counts.boxes, t("ui.export.card.boxes", { count: counts.boxes })),
              figure(counts.labeled ?? 0, t("ui.export.card.labeled_boxes", { count: counts.labeled ?? 0 })),
              figure(counts.unlabeled ?? 0, t("ui.export.card.unlabeled_boxes", { count: counts.unlabeled ?? 0 })),
            ]),
        ...(counts.masks > 0 ? [figure(counts.masks, t("ui.export.card.masks", { count: counts.masks }))] : []),
      ),
      el("p", { class: "muted", text: t("ui.export.card.layout", { layout: t(LAYOUT_TEXT[result.layout ?? ended.params.layout ?? "folders"]) }) }),
    );
    if ((counts.failed ?? 0) > 0) {
      const items = (result.failed ?? []).map((item) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: item.name }), el("span", { text: codeText(item.code, item.params ?? {}) })));
      lines.push(
        el("p", { class: "report-note", text: t("ui.export.card.failed_images", { count: counts.failed }) }),
        el("details", { class: "refused-details" }, el("summary", { class: "btn btn-secondary", text: t("ui.export.card.failed_open", { count: counts.failed }) }), el("ul", { class: "refused-list" }, ...items)),
      );
    }
    return lines;
  }

  return {
    element,
    update(next) {
      if (job === null || job.id !== next.id) {
        cancelling = false;
      }
      job = next;
      paint();
    },
    refresh() {
      signature = "";
      paint();
    },
    markCancelling() {
      cancelling = true;
      paint();
    },
    hide() {
      job = null;
      cancelling = false;
      paint();
    },
  };
}
