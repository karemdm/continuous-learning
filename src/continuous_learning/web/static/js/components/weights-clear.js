/**
 * Models > Versions: the action that clears the downloaded pretrained weights no version uses, and the list of the
 * weights that stay because a version predicts with them (or was trained from them). It reads `GET /api/cache`,
 * asks before it clears and is refused by the server while a job runs. No size is shown.
 * @module components/weights-clear
 */

import { ApiError, api, errorText, reasonText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";

/**
 * Create the block.
 * @returns {{element: HTMLElement, refresh: Function}} the block and a function that reads the weights again.
 */
export function createWeightsClear() {
  const s = { seq: 0 };
  s.element = el("section", { class: "weights-clear", "data-weights-clear": "", hidden: true });
  return { element: s.element, refresh: () => refresh(s) };
}

/**
 * Read the weights and draw the block (hidden when nothing was downloaded).
 * @param {Object} s - the state of the block.
 * @returns {Promise<void>} resolves when drawn.
 */
async function refresh(s) {
  s.seq += 1;
  const mine = s.seq;
  let data;
  try {
    data = await api("/api/cache", { quiet: true });
  } catch (failure) {
    if (failure instanceof ApiError) {
      return;
    }
    throw failure;
  }
  if (mine === s.seq) {
    draw(s, data);  // an older answer never replaces a newer one
  }
}

/**
 * Draw the line, the button and the weights in use.
 * @param {Object} s - the state of the block.
 * @param {Object} data - the answer of `GET /api/cache`.
 */
function draw(s, data) {
  const files = data.weights.files;
  const unused = files.filter((file) => !file.used);
  const used = [...new Set(files.filter((file) => file.used).map((file) => file.network))];
  s.element.hidden = files.length === 0;
  const busy = Boolean(data.busy);
  const button = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-weights-clear-button": "",
    text: t("ui.models.weights.clear"),
    disabled: busy || unused.length === 0,
    onclick: () => ask(s, unused.length),
  });
  const note = busy
    ? t("ui.models.weights.busy", { reason: reasonText(data.busy) })
    : unused.length === 0
      ? t("ui.models.weights.none_unused")
      : t("ui.models.weights.unused_count", { count: unused.length });
  s.element.replaceChildren(
    el("div", { class: "versions-line" }, el("span", { text: note }), button),
    el("p", { class: "muted", text: t("ui.models.weights.help") }),
    used.length === 0
      ? null
      : el("ul", { class: "storage-list" }, ...used.map((network) => el("li", { class: "storage-row" }, el("span", { class: "storage-name" }, el("span", { text: network }), el("span", { class: "badge", text: t("ui.storage.weights.used") }))))),
  );
}

/**
 * Ask before clearing.
 * @param {Object} s - the state of the block.
 * @param {number} count - how many files go.
 */
function ask(s, count) {
  const error = el("p", { class: "field-error", role: "alert" });
  const body = el("div", {}, el("p", { text: t("ui.models.weights.what", { count }) }), el("p", { class: "muted", text: t("ui.models.weights.redownload") }), error);
  openDialog({
    title: t("ui.models.weights.confirm"),
    body,
    actions: [{ label: t("ui.models.weights.delete"), kind: "danger", onClick: () => clearUnused(s, error) }],
  });
}

/**
 * Call the server to clear the weights no version uses.
 * @param {Object} s - the state of the block.
 * @param {HTMLElement} error - where a refusal is written.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function clearUnused(s, error) {
  try {
    await api("/api/storage/weights/clear", { method: "POST", body: {}, quiet: true });
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    error.textContent = errorText(failure);
    return false;
  }
  showToast(t("ui.storage.done"), { kind: "ok" });
  refresh(s);
  return undefined;
}
