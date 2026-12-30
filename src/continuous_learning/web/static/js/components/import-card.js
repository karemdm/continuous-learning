/**
 * The progress card of an import: what is happening, a bar, "done of total", the time left (only when the API
 * gives one) and a Cancel button that says its consequence.
 *
 * The card is built once and updated in place, so the focus stays on the Cancel button while the numbers move.
 * The text is repainted from the last state when the language changes (`refresh`). A screen reader hears the
 * phase changes only (`role="status"`), not every number.
 * @module components/import-card
 */

import { el } from "../shell/dom.js";
import { folderName, formatDuration, formatPercent, sourceFormatName } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";

/**
 * Pick the title of a state.
 * @param {Object} state - the progress state (see `import-session`).
 * @returns {string} the translated title.
 */
function titleOf(state) {
  if (state.cancelling) {
    return t("ui.data.import.title.cancelling");
  }
  switch (state.stage) {
    case "sending":
      return t("ui.data.import.title.sending");
    case "queued":
      return t("ui.data.import.title.queued");
    case "scanning":
      return t(state.source === "video" ? "ui.data.import.title.frames" : "ui.data.import.title.scanning");
    case "labeling":
      return t("ui.data.import.title.labeling");
    case "frames":
      return t("ui.data.import.title.frames");
    default:
      return t("ui.data.import.title.importing");
  }
}

/**
 * Say where the images come from.
 * @param {Object} state - the progress state.
 * @returns {string} for example "From the folder Photos" (the last part of the path) or "From 340 files".
 */
function sourceOf(state) {
  if (state.source === "upload") {
    return t("ui.data.import.from_files", { count: state.files });
  }
  if (state.source === "boxes" || state.source === "shapes") {
    return t("ui.data.import.from_boxes", { format: sourceFormatName(state.format), path: folderName(state.path) });
  }
  if (state.source === "csv") {
    return t("ui.data.import.from_csv", { path: folderName(state.path) });
  }
  if (state.source === "video") {
    return t("ui.data.import.from_video", { path: folderName(state.path) });
  }
  return t("ui.data.import.from_folder", { path: folderName(state.path) });
}

/**
 * Work out the fraction of the bar and the numbers line.
 * @param {Object} state - the progress state.
 * @returns {{fraction: number|null, line: string}} the fraction from 0 to 1 (null when it is not known yet)
 *   and the text next to the bar.
 */
function progressOf(state) {
  if (state.stage === "sending") {
    const sent = Math.min(state.bytesSent ?? 0, state.bytesTotal ?? 0);
    return {
      fraction: state.bytesTotal ? sent / state.bytesTotal : null,
      line: t("ui.data.import.sent", { percent: formatPercent(state.bytesTotal ? sent / state.bytesTotal : 0) }),
    };
  }
  if (state.total === 0) {  // the folder is still listed: the images found so far, once there are some
    return { fraction: null, line: state.done > 0 ? t("ui.data.import.found", { count: state.done }) : "" };
  }
  if (state.stage === "labeling") {  // every image is added: the bar stays full and the labels have their own count
    return { fraction: 1, line: t("ui.data.import.labeling_progress", { done: state.done, total: state.total, count: state.total }) };
  }
  return {
    fraction: state.done / state.total,
    line: t("ui.data.import.progress", { done: state.done, total: state.total, count: state.total }),
  };
}

/**
 * Write the last state on the card.
 * @param {Object} s - the card: `{state, lastTitle, title, source, cancel, bar, line, batch, eta, note, live}`.
 */
function paintCard(s) {
  const { state, title, source, cancel, bar, line, batch, eta, note, live } = s;
  if (state === null) {
    return;
  }
  const text = titleOf(state);
  title.textContent = text;
  source.textContent = sourceOf(state);
  const { fraction, line: numbers } = progressOf(state);
  if (fraction === null) {
    bar.removeAttribute("value");
  } else {
    bar.value = Math.round(fraction * 100);
  }
  bar.setAttribute("aria-labelledby", "import-title");
  line.textContent = numbers;
  batch.hidden = !(state.batchCount > 1);
  batch.textContent = batch.hidden ? "" : t("ui.data.import.batch", { current: state.batch, total: state.batchCount });
  const etaOk = Number.isFinite(state.eta) && state.eta > 0 && state.stage === "importing" && !state.cancelling;
  eta.textContent = etaOk ? t("ui.data.import.eta", { time: formatDuration(state.eta) }) : "";
  cancel.disabled = Boolean(state.cancelling);
  cancel.lastElementChild.textContent = state.cancelling ? t("ui.data.import.cancelling") : t("ui.data.import.cancel");
  note.textContent = t("ui.data.import.cancel_note");
  if (text !== s.lastTitle) {
    live.textContent = text;
    s.lastTitle = text;
  }
}

/**
 * Build the progress card.
 * @param {Object} options - what the buttons do.
 * @param {Function} options.onCancel - called when Cancel is pressed.
 * @returns {{element: HTMLElement, update: Function, refresh: Function}} the card; `update(state)` shows a
 *   state, `refresh()` writes the last state again (after a language change).
 */
export function createImportCard({ onCancel }) {
  const title = el("h2", { class: "import-title" });
  const source = el("p", { class: "muted import-source" });
  const cancel = el("button", { type: "button", class: "btn btn-secondary", onclick: onCancel }, icon("stop"), el("span"));
  const bar = el("progress", { class: "import-bar", max: "100", "aria-labelledby": "import-title" });
  const line = el("span", { class: "import-line" });
  const batch = el("span", { class: "chip import-batch" });
  const eta = el("span", { class: "import-eta" });
  const note = el("p", { class: "muted import-note" });
  const live = el("p", { class: "sr-only", role: "status" });
  const element = el(
    "section",
    { class: "import-card", "aria-labelledby": "import-title", hidden: true },
    el(
      "div",
      { class: "import-head" },
      el("span", { class: "import-icon", "aria-hidden": "true" }, icon("upload")),
      el("div", { class: "import-text" }, title, source),
      cancel,
    ),
    bar,
    el("div", { class: "import-numbers" }, line, batch, eta),
    note,
    live,
  );
  title.id = "import-title";
  const s = { state: null, lastTitle: "", title, source, cancel, bar, line, batch, eta, note, live };

  const refresh = () => paintCard(s);

  return {
    element,
    update(next) {
      const wasHidden = element.hidden;
      s.state = next;
      element.hidden = false;
      if (wasHidden) {
        s.lastTitle = "";
      }
      refresh();
    },
    refresh,
    hide() {
      element.hidden = true;
      s.state = null;
      live.textContent = "";  // a hidden card keeps no text, so a language change cannot leave an old one behind
      s.lastTitle = "";
    },
  };
}
