/**
 * The Storage card of the application Settings: what the caches hold and the buttons that clear what the app
 * can rebuild (the embeddings cache of one project or of all, and the weights no version uses). Every clear asks
 * first, says how much it frees and is refused by the server while a job runs.
 * @module components/storage-card
 */

import { ApiError, api, errorText, reasonText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { clear, el } from "../shell/dom.js";
import { formatBytes } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";

/**
 * Build one line of a list: the name and the numbers on the left, the action on the right (below on a phone).
 * @param {string} name - the (already translated or user) name.
 * @param {string} detail - the numbers.
 * @param {HTMLElement|null} action - the button, or null.
 * @param {string} [mark] - a small label after the name (for example "In use").
 * @returns {HTMLElement} the `<li>`.
 */
function line(name, detail, action, mark = "") {
  return el(
    "li",
    { class: "storage-row" },
    el("span", { class: "storage-name" }, el("span", { text: name }), mark ? el("span", { class: "badge", text: mark }) : null),
    el("span", { class: "storage-detail", text: detail }),
    action,
  );
}

/**
 * Ask before clearing, then call the server and report what was freed.
 * @param {Object} options - what to confirm.
 * @param {string} options.title - the dialog title.
 * @param {string} options.what - what goes.
 * @param {number} options.bytes - what it frees, to say so.
 * @param {string} options.label - the confirm button.
 * @param {string} options.path - the clear route.
 * @param {Object} [options.body] - the JSON body of the request.
 * @param {Function} options.done - called after a successful clear (to read the sizes again).
 */
function confirmClear({ title, what, bytes, label, path, body, done }) {
  const error = el("p", { class: "field-error", role: "alert" });
  const content = el(
    "div",
    {},
    el("p", { text: what }),
    el("p", { text: t("ui.storage.confirm.frees", { size: formatBytes(bytes) }) }),
    el("p", { class: "muted", text: t("ui.storage.confirm.rebuilt") }),
    error,
  );
  /** @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal. */
  async function run() {
    try {
      const result = await api(path, { method: "POST", body: body ?? {}, quiet: true });
      showToast(t("ui.storage.done", { size: formatBytes(result.bytes) }), { kind: "ok" });
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      error.textContent = errorText(failure);
      return false;
    }
    done();
    return undefined;
  }
  openDialog({ title, body: content, actions: [{ label, kind: "danger", onClick: run }] });
}

/**
 * Draw the embeddings block.
 * @param {Object} data - the `embeddings` part of `GET /api/cache`.
 * @param {boolean} busy - whether a job runs (the buttons stay off).
 * @param {Function} reload - read the sizes again.
 * @returns {HTMLElement} the block.
 */
function embeddingsBlock(data, busy, reload) {
  const rows = data.projects.filter((project) => project.vectors > 0);
  const all = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-storage": "clear-embeddings",
    text: t("ui.storage.clear_all"),
    disabled: busy || data.bytes === 0,
    onclick: () =>
      confirmClear({
        title: t("ui.storage.embeddings.confirm_all"),
        what: t("ui.storage.embeddings.what_all", { count: data.vectors }),
        bytes: data.bytes,
        label: t("ui.storage.clear_all"),
        path: "/api/cache/embeddings/clear",
        done: reload,
      }),
  });
  const list = el("ul", { class: "storage-list" });
  for (const project of rows) {
    const button = el("button", {
      type: "button",
      class: "btn btn-secondary",
      "data-storage": "clear-project",
      "aria-label": t("ui.storage.clear_project", { name: project.name }),
      text: t("ui.storage.clear"),
      disabled: busy,
      onclick: () =>
        confirmClear({
          title: t("ui.storage.embeddings.confirm_project", { name: project.name }),
          what: t("ui.storage.embeddings.what_project", { count: project.vectors, name: project.name }),
          bytes: project.bytes,
          label: t("ui.storage.clear"),
          path: "/api/cache/embeddings/clear",
          body: { project: project.id },
          done: reload,
        }),
    });
    list.append(line(project.name, `${t("ui.storage.vectors", { count: project.vectors })} · ${formatBytes(project.bytes)}`, button));
  }
  return el(
    "div",
    { class: "storage-block", "data-storage-block": "embeddings" },
    el("div", { class: "storage-head" }, el("h3", { text: t("ui.storage.embeddings.title") }), all),
    el("p", { class: "muted", text: t("ui.storage.embeddings.help") }),
    data.bytes === 0
      ? el("p", { class: "storage-empty", text: t("ui.storage.empty") })
      : el("p", { class: "storage-total", text: `${t("ui.storage.vectors", { count: data.vectors })} · ${formatBytes(data.bytes)}` }),
    list,
  );
}

/**
 * Draw the weights block.
 * @param {Object} data - the `weights` part of `GET /api/cache`.
 * @param {boolean} busy - whether a job runs.
 * @param {Function} reload - read the sizes again.
 * @returns {HTMLElement} the block.
 */
function weightsBlock(data, busy, reload) {
  const unused = data.files.filter((file) => !file.used);
  const button = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-storage": "clear-weights",
    text: t("ui.storage.weights.clear", { size: formatBytes(data.unused_bytes) }),
    disabled: busy || unused.length === 0,
    onclick: () =>
      confirmClear({
        title: t("ui.storage.weights.confirm"),
        what: t("ui.storage.weights.what", { count: unused.length }),
        bytes: data.unused_bytes,
        label: t("ui.storage.weights.delete"),
        path: "/api/cache/weights/clear",
        done: reload,
      }),
  });
  const list = el("ul", { class: "storage-list" });
  for (const file of data.files) {
    list.append(line(file.network, formatBytes(file.bytes), null, file.used ? t("ui.storage.weights.used") : t("ui.storage.weights.unused")));
  }
  return el(
    "div",
    { class: "storage-block", "data-storage-block": "weights" },
    el("div", { class: "storage-head" }, el("h3", { text: t("ui.storage.weights.title") }), button),
    el("p", { class: "muted", text: t("ui.storage.weights.help") }),
    data.files.length === 0 ? el("p", { class: "storage-empty", text: t("ui.storage.weights.empty") }) : list,
  );
}

/**
 * Fill the Storage card: read the sizes and draw both blocks.
 * @param {HTMLElement} card - the card element of the Settings page.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function showStorage(card) {
  const body = card.querySelector("[data-storage-body]");
  /** Read the sizes and draw them again. */
  async function load() {
    let report;
    try {
      report = await api("/api/cache", { quiet: true });
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      clear(body);
      body.append(el("p", { class: "field-error", role: "alert", text: errorText(failure) }));
      return;
    }
    const busy = Boolean(report.busy);
    clear(body);
    if (busy) {
      body.append(el("p", { class: "notice-note", role: "status", text: t("ui.storage.busy", { reason: reasonText(report.busy) }) }));
    }
    body.append(embeddingsBlock(report.embeddings, busy, load), weightsBlock(report.weights, busy, load));
  }
  /** Draw again in the new language; stop listening once the card left the page. */
  function redraw() {
    if (card.isConnected) {
      load();
    } else {
      document.removeEventListener("cl:language", redraw);
    }
  }
  document.addEventListener("cl:language", redraw);
  await load();
}
