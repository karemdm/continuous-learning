/**
 * The example project: a small public dataset offered from the Projects page. The dialog shows what it is, its
 * author, source and licence; Download asks for consent (the same dialog the model weights use), downloads with a
 * progress bar that can be cancelled (closing the dialog cancels too), then makes a project of the example's type
 * (classification or detection) with the classes of the dataset and goes to it while its images are imported.
 * @module components/example-dialog
 */

import { ApiError, api, errorText, quietly, report } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatList, formatPercent } from "../shell/format.js";
import { currentLanguage, t } from "../shell/i18n.js";
import { cancelJob, pollJob } from "../shell/poll.js";
import { projectHref } from "../shell/routes.js";
import { showToast } from "../shell/toast.js";
import { askConsent } from "./learn-consent.js";

/**
 * Give the text of an example in the language in use.
 * @param {Object<string, string>} texts - the text per language.
 * @returns {string} the text, in English when the language has none.
 */
function localizedText(texts) {
  return texts[currentLanguage()] ?? texts.en;
}

/**
 * Draw an external link that opens in another tab.
 * @param {string} href - the address.
 * @param {string} text - what to write.
 * @param {string} [label] - the accessible name, when the text alone repeats on the page.
 * @returns {HTMLElement} the `<a>`.
 */
function link(href, text, label) {
  return el("a", { href, target: "_blank", rel: "noopener noreferrer", "aria-label": label, text });
}

/**
 * Say that the cancel was asked for; the job takes a moment to stop.
 * @param {Object} d - the state of the download (see `followDownload`): its status line, its bar (made
 *   indeterminate) and the dialog, whose button says it too.
 */
function showCancelling(d) {
  d.text.textContent = t("ui.example.progress.cancelling");
  d.bar.removeAttribute("value");
  d.dialog.element.querySelector(".dialog-foot .btn").textContent = t("ui.example.progress.cancelling");
}

/**
 * Ask the server to cancel the download.
 * @param {{jobId: string}} d - the state of the download (see `followDownload`).
 */
function cancelDownload(d) {
  quietly(cancelJob(d.jobId));
}

/**
 * Handle the press of Cancel: ask for the cancel, show the job it gives back, and keep the button disabled until
 * the job has ended.
 * @param {Object} d - the state of the download (see `followDownload`).
 * @returns {Promise<boolean>} resolves false once the job has ended.
 */
function pressCancel(d) {
  cancelJob(d.jobId).then((job) => job && !d.finished && showProgress(d, job), () => undefined);
  return new Promise((done) => {
    d.ended = () => done(false);
  });
}

/**
 * Handle the closing of the dialog: unless the job ended, cancel it and give up.
 * @param {Object} d - the state of the download (see `followDownload`).
 */
function closeDownload(d) {
  if (!d.finished) {
    cancelDownload(d);
    d.controller.abort();
    d.resolve(false);
  }
}

/**
 * Show the progress of a running job, or that its cancel was asked.
 * @param {Object} d - the state of the download (see `followDownload`).
 * @param {{state: string, progress: {done: number, total: number}, cancel_requested: boolean}} job - the job as
 *   the API gives it.
 */
function showProgress(d, job) {
  const { done, total } = job.progress;
  if (job.cancel_requested === true) {
    showCancelling(d);
  } else if (job.state === "running" && total > 0) {
    d.bar.value = Math.round((done / total) * 100);
    d.text.textContent = t("ui.example.progress.text", { name: d.name, percent: formatPercent(done / total) });
  }
}

/**
 * Close the dialog and settle the download when the job ended.
 * @param {Object} d - the state of the download (see `followDownload`).
 * @param {Object|null} job - the final job, or null when the polling was aborted.
 */
function finishDownload(d, job) {
  d.finished = true;
  d.ended();
  d.dialog.close();
  if (job === null) {
    d.resolve(false);
    return;
  }
  if (job.state === "failed") {
    showToast(errorText(new ApiError(0, job.error_code ?? "unknown", job.error_params ?? {}, "")), { kind: "error" });
  } else if (job.state === "cancelled" || job.result?.cancelled) {
    showToast(t("ui.example.progress.cancelled"));
  }
  d.resolve(job.state === "done" && !job.result?.cancelled);
}

/**
 * Close the dialog and give up when the polling failed.
 * @param {Object} d - the state of the download (see `followDownload`).
 */
function failDownload(d) {
  d.finished = true;
  d.dialog.close();
  d.resolve(false);
}

/**
 * Open the progress dialog and follow the job until it ends.
 * @param {Object} example - the example.
 * @param {string} jobId - the download job.
 * @param {Function} resolve - settles the promise of `followDownload`.
 */
function openProgress(example, jobId, resolve) {
  const text = el("p", { role: "status", id: "example-progress-text", text: t("ui.example.progress.queued") });
  const bar = el("progress", { class: "import-bar", max: "100", "aria-labelledby": "example-progress-text" });
  // `ended` resolves the Cancel button once the job has ended, so the button stays disabled until then
  const d = { jobId, resolve, text, bar, controller: new AbortController(), name: localizedText(example.name), finished: false, ended: () => undefined, dialog: null };
  d.dialog = openDialog({
    title: t("ui.example.progress.title"),
    body: el("div", { class: "form", "data-example-progress": "" }, text, bar),
    actions: [{ label: t("ui.example.progress.cancel"), kind: "secondary", onClick: () => pressCancel(d) }],
    closeButton: false,
    onClose: () => closeDownload(d),
  });
  pollJob(jobId, (job) => showProgress(d, job), d.controller.signal)
    .then((job) => finishDownload(d, job))
    .catch(() => failDownload(d));
}

/**
 * Show the progress of the download and let the person cancel it.
 * @param {Object} example - the example.
 * @param {string} jobId - the download job.
 * @returns {Promise<boolean>} true when the download finished, false when it was cancelled or failed (the reason is
 *   shown as a toast).
 */
function followDownload(example, jobId) {
  return new Promise((resolve) => openProgress(example, jobId, resolve));
}

/**
 * Download an example when it is not here yet (asking first), then make the project and go to it.
 * @param {Object} example - the example, as `GET /api/examples` gives it.
 * @param {Function} [onCreated] - called with the new project before the page changes.
 */
async function start(example, onCreated) {
  try {
    if (!example.ready) {
      let job;
      try {
        job = await api(`/api/examples/${example.id}/download`, { method: "POST", body: { consent: false }, quiet: true });
      } catch (failure) {
        if (!(failure instanceof ApiError) || failure.code !== "example_consent_required") {
          throw failure;
        }
        if (!(await askConsent(failure.params, "ui.example.consent.accept", localizedText(example.name), "example"))) {
          return;
        }
        job = await api(`/api/examples/${example.id}/download`, { method: "POST", body: { consent: true }, quiet: true });
      }
      if (!(await followDownload(example, job.id))) {
        return;
      }
    }
    const made = await api(`/api/examples/${example.id}/project`, { method: "POST", body: { language: currentLanguage() }, quiet: true });
    showToast(t("ui.example.created", { name: made.project.name }), { kind: "ok" });
    onCreated?.(made.project);
    window.location.hash = projectHref(made.project.id, "data");
  } catch (failure) {
    report(failure);
  }
}

/**
 * Draw one example of the list.
 * @param {Object} example - the example.
 * @param {Function} choose - called with the example when the person presses its button.
 * @returns {HTMLElement} the `<section>`.
 */
function exampleCard(example, choose) {
  const name = localizedText(example.name);
  const source = t("ui.example.source");
  const action = t(example.ready ? "ui.example.create" : "ui.example.download");
  return el(
    "section",
    { class: "example-card", "data-example": example.id },
    el("h3", { text: name }),
    el("p", { text: localizedText(example.description) }),
    el("p", { class: "muted", text: t("ui.example.facts", { images: example.images, names: formatList(example.classes) }) }),
    el("p", { class: "muted" }, t("ui.example.author", { author: example.author }), " ", link(example.source, source, t("ui.example.named", { text: source, name }))),
    el("p", { class: "muted" }, link(example.licence_url, t("ui.example.licence", { licence: example.licence }))),
    el("button", { type: "button", class: "btn btn-primary", "data-example-start": example.id, "aria-label": t("ui.example.named", { text: action, name }), text: action, onclick: () => choose(example) }),
  );
}

/**
 * Close the dialog of the examples and start the one picked.
 * @param {{dialog: {close: Function}}} host - holds the open dialog.
 * @param {Object} example - the example picked.
 * @param {Function} [onCreated] - called with the new project before the page changes.
 */
function choose(host, example, onCreated) {
  host.dialog.close();
  start(example, onCreated);
}

/**
 * Open the dialog of the example projects.
 * @param {Function} [onCreated] - called with the new project before the page changes.
 * @returns {Promise<void>} resolves when the dialog is open (or the error is shown).
 */
export async function openExampleDialog(onCreated) {
  let listing;
  try {
    listing = await api("/api/examples", { quiet: true });
  } catch (failure) {
    report(failure);
    return;
  }
  const host = { dialog: null };
  const cards = listing.examples.map((example) => exampleCard(example, (picked) => choose(host, picked, onCreated)));
  host.dialog = openDialog({
    title: t("ui.example.title"),
    body: el("div", { class: "form" }, el("p", { class: "muted", text: t("ui.example.intro") }), ...(cards.length ? cards : [el("p", { text: t("ui.example.empty") })])),
  });
}
