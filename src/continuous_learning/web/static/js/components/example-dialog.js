/**
 * The example project: a small public dataset offered from the Projects page. The dialog shows what it is, its
 * author, source and licence; Download asks for consent (the same dialog the model weights use), downloads with a
 * progress bar that can be cancelled (closing the dialog cancels too), then makes a project of the example's type
 * (classification or detection) with the classes of the dataset and goes to it while its images are imported. The consent dialog says how big the download is.
 * @module components/example-dialog
 */

import { ApiError, api, errorText, quietly, report } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatList, formatPercent } from "../shell/format.js";
import { currentLanguage, t } from "../shell/i18n.js";
import { pollJob } from "../shell/poll.js";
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
 * @returns {HTMLElement} the `<a>`.
 */
function link(href, text) {
  return el("a", { href, target: "_blank", rel: "noopener noreferrer", text });
}

/**
 * Say at once that the cancel was asked for; the job takes a moment to stop.
 * @param {HTMLElement} text - the status line of the dialog.
 * @param {HTMLProgressElement} bar - the progress bar, made indeterminate.
 * @param {Object} dialog - the open dialog, whose button says it too.
 */
function showCancelling(text, bar, dialog) {
  text.textContent = t("ui.example.progress.cancelling");
  bar.removeAttribute("value");
  dialog.element.querySelector(".dialog-foot .btn").textContent = t("ui.example.progress.cancelling");
}

/**
 * Show the progress of the download and let the person cancel it.
 * @param {Object} example - the example.
 * @param {string} jobId - the download job.
 * @returns {Promise<boolean>} true when the download finished, false when it was cancelled or failed (the reason is
 *   shown as a toast).
 */
function followDownload(example, jobId) {
  return new Promise((resolve) => {
    const controller = new AbortController();
    const name = localizedText(example.name);
    const text = el("p", { role: "status", id: "example-progress-text", text: t("ui.example.progress.queued") });
    const bar = el("progress", { class: "import-bar", max: "100", "aria-labelledby": "example-progress-text" });
    let finished = false;
    let cancelling = false;
    let ended = () => undefined;  // set below: resolves when the job has ended, so the Cancel button stays disabled
    const cancel = () => quietly(api(`/api/jobs/${jobId}/cancel`, { method: "POST", quiet: true }));
    const dialog = openDialog({
      title: t("ui.example.progress.title"),
      body: el("div", { class: "form", "data-example-progress": "" }, text, bar),
      actions: [{ label: t("ui.example.progress.cancel"), kind: "secondary", onClick: () => { cancel(); cancelling = true; showCancelling(text, bar, dialog); return new Promise((done) => { ended = () => done(false); }); } }],
      closeButton: false,
      onClose: () => {
        if (!finished) {
          cancel();
          controller.abort();
          resolve(false);
        }
      },
    });
    pollJob(
      jobId,
      (job) => {
        const { done, total } = job.progress;
        if (job.state === "running" && total > 0 && !cancelling) {
          bar.value = Math.round((done / total) * 100);
          text.textContent = t("ui.example.progress.text", { name, percent: formatPercent(done / total) });
        }
      },
      controller.signal,
    )
      .then((job) => {
        finished = true;
        ended();
        dialog.close();
        if (job === null) {
          return resolve(false);
        }
        if (job.state === "failed") {
          showToast(errorText(new ApiError(0, job.error_code ?? "unknown", job.error_params ?? {}, "")), { kind: "error" });
        } else if (job.state === "cancelled" || job.result?.cancelled) {
          showToast(t("ui.example.progress.cancelled"));
        }
        return resolve(job.state === "done" && !job.result?.cancelled);
      })
      .catch(() => {
        finished = true;
        dialog.close();
        resolve(false);
      });
  });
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
  return el(
    "section",
    { class: "example-card", "data-example": example.id },
    el("h3", { text: localizedText(example.name) }),
    el("p", { text: localizedText(example.description) }),
    el("p", { class: "muted", text: t("ui.example.facts", { images: example.images, names: formatList(example.classes) }) }),
    el("p", { class: "muted" }, t("ui.example.author", { author: example.author }), " ", link(example.source, t("ui.example.source"))),
    el("p", { class: "muted" }, link(example.licence_url, t("ui.example.licence", { licence: example.licence }))),
    el("button", { type: "button", class: "btn btn-primary", "data-example-start": example.id, text: t(example.ready ? "ui.example.create" : "ui.example.download"), onclick: () => choose(example) }),
  );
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
  const choose = (example) => {
    dialog.close();
    start(example, onCreated);
  };
  const cards = listing.examples.map((example) => exampleCard(example, choose));
  const dialog = openDialog({
    title: t("ui.example.title"),
    body: el("div", { class: "form" }, el("p", { class: "muted", text: t("ui.example.intro") }), ...(cards.length ? cards : [el("p", { text: t("ui.example.empty") })])),
  });
}
