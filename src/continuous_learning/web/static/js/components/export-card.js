/**
 * The card of an export: progress while it runs (with a Cancel that says its consequence) and, when it ends, a
 * strip of one line: the format, the counts inline and the folder it wrote, with Copy path and Hide. The figures
 * and the layout open with Details. A cancelled export says that nothing was left in the folder; a failed one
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
const EXPORT_KIND = "export_dataset";
const FORMAT_TEXT = { folders: "ui.export.card.format.folders", csv: "ui.export.card.format.csv", coco: "ui.export.card.format.coco", yolo: "ui.export.card.format.yolo", cvat: "ui.export.card.format.cvat", voc: "ui.export.card.format.voc", labelme: "ui.export.card.format.labelme", masks: "ui.export.card.format.masks", mask_classes: "ui.export.card.format.mask_classes", training_set: "ui.export.card.format.training_set", results: "ui.export.card.format.results" };
const LAYOUT_TEXT = { folders: "ui.export.layout.folders", csv: "ui.export.layout.csv", coco: "ui.export.layout.coco", yolo: "ui.export.layout.yolo", cvat: "ui.export.layout.cvat", voc: "ui.export.layout.voc", labelme: "ui.export.layout.labelme", masks: "ui.export.layout.masks", mask_classes: "ui.export.layout.mask_classes", training_set: "ui.export.layout.training_set", results: "ui.export.layout.results" };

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
 * Pick the tone of a card of an export that ended.
 * @param {Object} ended - the job.
 * @returns {string} "danger" for a failed export, "warn" for a cancelled one or one that left images out, "ok"
 *   otherwise.
 */
function toneOf(ended) {
  if (ended.state === "failed") {
    return "danger";
  }
  const left = (ended.result?.counts?.failed ?? 0) > 0;  // images that could not be copied need a look
  return ended.state === "cancelled" || ended.result?.cancelled === true || left ? "warn" : "ok";
}

/**
 * Write the counts of a finished export in one line.
 * @param {Object} counts - the `counts` of the job result.
 * @returns {string} for example "10 images, 52 boxes".
 */
function countsLine(counts) {
  const parts = [t("ui.export.card.sum.images", { count: counts.images ?? 0 })];
  if (counts.boxes !== undefined) {
    parts.push(t("ui.export.card.sum.boxes", { count: counts.boxes }));
  }
  if (counts.shapes !== undefined) {
    parts.push(t("ui.export.card.sum.shapes", { count: counts.shapes }));
  }
  if (counts.masks > 0) {
    parts.push(t("ui.export.card.sum.masks", { count: counts.masks }));
  }
  if (counts.kept_to_measure_left_out > 0) {
    parts.push(t("ui.export.card.sum.left_out", { count: counts.kept_to_measure_left_out }));
  }
  return parts.join(", ");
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
 * Build the figures of a finished export: the images, then the labeled and unlabeled images (a type of classes) or
 * the boxes or shapes with the labeled and unlabeled images, then the masks; for a training set, the images of each
 * part.
 * @param {Object} counts - the `counts` of the job result.
 * @returns {HTMLElement[]} the list items.
 */
function figuresOf(counts) {
  if (counts.train !== undefined) {  // a training set: the images of each part
    return [figure(counts.images ?? 0, t("ui.export.card.images", { count: counts.images ?? 0 })), ...["train", "val", "test"].map((part) => figure(counts[part] ?? 0, t(`ui.trainset.part.${part}`)))];
  }
  const labeled = counts.labeled ?? 0;
  const unlabeled = counts.unlabeled ?? 0;
  const items = [figure(counts.images ?? 0, t("ui.export.card.images", { count: counts.images ?? 0 }))];
  if (counts.boxes === undefined && counts.shapes === undefined) {
    items.push(figure(labeled, t("ui.export.card.labeled", { count: labeled })), figure(unlabeled, t("ui.export.card.unlabeled", { count: unlabeled })));
  } else if (counts.shapes === undefined) {
    items.push(figure(counts.boxes, t("ui.export.card.boxes", { count: counts.boxes })), figure(labeled, t("ui.export.card.labeled_boxes", { count: labeled })), figure(unlabeled, t("ui.export.card.unlabeled_boxes", { count: unlabeled })));
  } else {
    items.push(figure(counts.shapes, t("ui.export.card.shapes", { count: counts.shapes })), figure(labeled, t("ui.export.card.labeled_shapes", { count: labeled })), figure(unlabeled, t("ui.export.card.unlabeled_shapes", { count: unlabeled })));
  }
  if (counts.masks > 0) {
    items.push(figure(counts.masks, t("ui.export.card.masks", { count: counts.masks })));
  }
  if (counts.kept_to_measure_left_out > 0) {
    items.push(figure(counts.kept_to_measure_left_out, t("ui.export.card.left_out", { count: counts.kept_to_measure_left_out })));
  }
  return items;
}

/**
 * Show or hide the details of a finished export.
 * @param {HTMLElement} more - the details.
 * @param {HTMLButtonElement} toggle - the Details button.
 */
function flipDetails(more, toggle) {
  more.hidden = !more.hidden;
  toggle.setAttribute("aria-expanded", String(!more.hidden));
}

/**
 * Copy the folder of an export and say so.
 * @param {string} folder - the folder.
 */
function copyFolder(folder) {
  navigator.clipboard?.writeText(folder).then(() => showToast(t("ui.export.card.copied"), { kind: "ok" }), () => undefined);
}

/**
 * Build the strip of an export that ended: the icon, the sentence, the folder and the buttons.
 * @param {Object} s - the state of the card.
 * @param {Object} ended - the job.
 * @param {HTMLElement} more - the details the Details button opens.
 * @returns {HTMLElement} the head.
 */
function endedHead(s, ended, more) {
  const result = ended.result ?? {};
  const cancelled = ended.state === "cancelled" || result.cancelled === true;
  const failed = ended.state === "failed";
  const plain = !(failed || cancelled);
  const layout = result.layout ?? ended.params.layout ?? "folders";
  const folder = result.folder ?? ended.params.folder ?? "";
  const text = failed
    ? t("ui.export.card.failed")
    : cancelled
      ? t("ui.export.card.cancelled")
      : t("ui.export.card.sum.done", { format: formatName(layout, ended.params), parts: countsLine(result.counts ?? {}) });
  const hide = el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: () => s.onDismiss(ended.id) }, icon("close"), el("span", { class: "report-dismiss-text", text: t("ui.export.card.dismiss") }));
  const copy = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.export.card.copy"), onclick: () => copyFolder(folder) });
  const toggle = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-expanded": String(!more.hidden), "aria-controls": "export-more" }, el("span", { text: t("ui.data.report.details") }));
  toggle.addEventListener("click", () => flipDetails(more, toggle));
  return el(
    "div",
    { class: "report-head" },
    el("span", { class: "report-icon", "aria-hidden": "true" }, icon(plain ? "check" : "warning")),
    el(
      "div",
      { class: "report-text" },
      el("h2", { class: "export-title", text: text }),
      plain ? el("p", { class: "export-folder", title: folder }, el("span", { class: "muted", text: `${t("ui.export.card.folder")} ` }), el("code", { text: folder })) : null,
    ),
    el("div", { class: "report-actions" }, plain ? copy : null, plain ? toggle : null, hide),
  );
}

/**
 * Name the format of an export: a training set also says its format of objects (COCO, YOLO or mask PNG).
 * @param {string} layout - the layout written.
 * @param {Object} params - the parameters of the job.
 * @returns {string} the name.
 */
function formatName(layout, params) {
  const name = t(FORMAT_TEXT[layout] ?? FORMAT_TEXT.folders);
  return layout === "training_set" && FORMAT_TEXT[params?.format] ? `${name} (${t(FORMAT_TEXT[params.format])})` : name;
}

/**
 * Add the notes of a finished export to its details: the layout, the overlaps, the parts and the images left out.
 * @param {HTMLElement} more - the details.
 * @param {Object} result - the result of the job.
 * @param {string} layout - the layout written.
 */
function endedNotes(more, result, layout) {
  const counts = result.counts ?? {};
  more.append(el("p", { class: "report-note muted", text: t("ui.export.card.layout", { layout: t(LAYOUT_TEXT[layout]) }) }));
  if ((counts.overlapping ?? 0) > 0) {
    more.append(el("p", { class: "report-note", text: t("ui.export.card.overlapping", { count: counts.overlapping }) }));
  }
  if ((counts.multipart ?? 0) > 0) {
    more.append(el("p", { class: "report-note", text: t("ui.export.card.multipart", { count: counts.multipart }) }));
  }
  if ((counts.without_answer ?? 0) > 0) {
    more.append(el("p", { class: "report-note muted", text: t("ui.export.card.without_answer", { count: counts.without_answer }) }));
  }
  if ((counts.failed ?? 0) > 0) {
    const items = (result.failed ?? []).map((item) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: item.name }), el("span", { text: codeText(item.code, item.params ?? {}) })));
    more.append(
      el("p", { class: "report-note", text: t("ui.export.card.failed_images", { count: counts.failed }) }),
      el("details", { class: "refused-details" }, el("summary", { class: "btn btn-secondary", text: t("ui.export.card.failed_open", { count: counts.failed }) }), el("ul", { class: "refused-list" }, ...items)),
    );
  }
}

/**
 * Draw an export that ended.
 * @param {Object} s - the state of the card.
 * @param {Object} ended - the job.
 * @returns {HTMLElement[]} the content.
 */
function paintEnded(s, ended) {
  s.liveBar = null;
  s.liveLine = null;
  const result = ended.result ?? {};
  const cancelled = ended.state === "cancelled" || result.cancelled === true;
  const failed = ended.state === "failed";
  const more = el("div", { class: "report-more", id: "export-more", hidden: !(failed || cancelled) });
  const head = endedHead(s, ended, more);
  if (failed) {
    more.append(el("p", { class: "report-note", text: `${codeText(ended.error_code ?? "unknown", ended.error_params ?? {})} ${t("ui.export.card.nothing_left")}` }));
    return [head, more];
  }
  if (cancelled) {
    more.append(el("p", { class: "report-note", text: t("ui.export.card.nothing_left") }));
    return [head, more];
  }
  more.append(el("ul", { class: "figures" }, ...figuresOf(result.counts ?? {})));
  endedNotes(more, result, result.layout ?? ended.params.layout ?? "folders");
  return [head, more];
}

/**
 * Move the bar and the numbers of a running export.
 * @param {Object} s - the state of the card.
 * @param {Object} current - the job.
 */
function showNumbers(s, current) {
  const { done, total } = current.progress;
  if (total > 0) {
    s.liveBar.value = Math.round((done / total) * 100);
  }
  s.liveLine.textContent = total > 0 ? t("ui.data.import.progress", { done, total, count: total }) : "";
}

/**
 * Draw a running or waiting export.
 * @param {Object} s - the state of the card.
 * @param {Object} current - the job.
 * @returns {HTMLElement[]} the content.
 */
function paintRunning(s, current) {
  const { cancelling } = s;
  const bar = el("progress", { class: "import-bar", max: "100", "aria-labelledby": "export-card-title" });
  const line = el("span", { class: "import-line" });
  s.liveBar = bar;
  s.liveLine = line;
  showNumbers(s, current);
  const title = cancelling ? t("ui.export.card.cancelling") : current.state === "queued" ? t("ui.export.card.queued") : t("ui.export.card.running");
  const cancel = el("button", { type: "button", class: "btn btn-secondary", disabled: cancelling, onclick: () => s.onCancel(current.id) }, icon("stop"), el("span", { text: cancelling ? t("ui.export.card.cancelling") : t("ui.export.card.cancel") }));
  return [
    el("div", { class: "import-head" }, el("span", { class: "import-icon", "aria-hidden": "true" }, icon("upload")), el("div", { class: "import-text" }, el("h2", { class: "import-title", id: "export-card-title", text: title }), el("p", { class: "muted import-source", text: t("ui.export.card.to", { folder: current.params.folder ?? "" }) })), cancel),
    bar,
    el("div", { class: "import-numbers" }, line),
    el("p", { class: "muted import-note", text: t("ui.export.card.cancel_note") }),
  ];
}

/**
 * Draw the card for the last job.
 * @param {Object} s - the state of the card.
 */
function paint(s) {
  const { job, element } = s;
  if (job === null) {
    element.hidden = true;
    element.replaceChildren();
    return;
  }
  element.hidden = false;
  const ended = FINISHED_STATES.includes(job.state);
  const shown = `${ended}:${job.state}:${s.cancelling}:${job.id}`;
  if (!ended && shown === s.signature && s.liveBar !== null) {  // only the numbers moved: keep the Cancel button (and its focus)
    showNumbers(s, job);
    return;
  }
  s.signature = shown;
  element.className = ended ? `report report-compact report-${toneOf(job)} export-card` : "import-card export-card";
  element.replaceChildren(...(ended ? paintEnded(s, job) : paintRunning(s, job)));
}

/**
 * Draw a state of a job (a new job starts without Cancelling).
 * @param {Object} s - the state of the card.
 * @param {Object} next - the job.
 */
function update(s, next) {
  if (s.job === null || s.job.id !== next.id) {
    s.cancelling = false;
  }
  s.job = next;
  paint(s);
}

/**
 * Draw the last state again, from scratch (after a change of the language).
 * @param {Object} s - the state of the card.
 */
function refresh(s) {
  s.signature = "";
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
 * Empty the card.
 * @param {Object} s - the state of the card.
 */
function hide(s) {
  s.job = null;
  s.cancelling = false;
  paint(s);
}

/**
 * Build the card.
 * @param {Object} options - what the buttons do.
 * @param {Function} options.onCancel - called with the job id when Cancel is pressed.
 * @param {Function} options.onDismiss - called with the job id when "Hide" is pressed.
 * @returns {{element: HTMLElement, update: Function, refresh: Function, markCancelling: Function, hide: Function}} the
 *   card; `update(job)` draws a state, `refresh()` draws the last one again (after a language change),
 *   `markCancelling()` says the cancel was asked and `hide()` empties it.
 */
export function createExportCard({ onCancel, onDismiss }) {
  const element = el("section", { class: "import-card export-card", hidden: true, "aria-live": "polite" });
  const s = { onCancel, onDismiss, job: null, cancelling: false, signature: "", liveBar: null, liveLine: null, element };
  return {
    element,
    update: (next) => update(s, next),
    refresh: () => refresh(s),
    markCancelling: () => markCancelling(s),
    hide: () => hide(s),
  };
}
