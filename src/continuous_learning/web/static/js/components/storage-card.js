/**
 * The "Components and caches" card of the application Settings: the environment of the models and the installed
 * components (`components-card.js`), then the caches and the buttons that clear what the app can rebuild (the
 * weights no version uses, the install cache, the model library caches, the embeddings of one project or of all,
 * the thumbnails), and the setting that clears the weights no version needs after each learning. Every clear asks first and is refused by the server while a job runs. Each block names its
 * folder; the trash of deleted projects comes last, with Empty the trash and a link to the Trash page
 * (`trash-page.js`). A folder cache says how many files it holds; nothing here shows a size.
 * @module components/storage-card
 */

import { ApiError, api, errorText, reasonText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { formatNumber } from "../shell/format.js";
import { clear, el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { componentSections } from "./components-card.js";

/** The caches that are one folder of the app, before the embeddings (`POST /api/storage/{kind}/clear`). */
const FOLDER_CACHES = ["pip", "hub"];
/** Versions named on the line of a weights file before "and N more". */
const SHOWN_VERSIONS = 3;
/** Hex digits of a revision shown on the line of a weights file. */
const REVISION_DIGITS = 7;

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
 * Name the folder (or folders) of a cache.
 * @param {string[]} paths - the absolute paths.
 * @returns {HTMLElement} the line.
 */
function pathLine(paths) {
  return el("p", { class: "muted storage-path", "data-storage-path": "", text: t("ui.storage.path", { path: paths.join(", ") }) });
}

/**
 * Call the clear route of a confirmed dialog.
 * @param {Object} options - what to send and where to show a refusal.
 * @param {string} options.path - the clear route.
 * @param {Object} [options.body] - the JSON body of the request.
 * @param {HTMLElement} options.error - the line that shows the refusal.
 * @param {Function} options.done - called after a successful clear.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function runClear({ path, body, error, done }) {
  try {
    await api(path, { method: "POST", body: body ?? {}, quiet: true });
    showToast(t("ui.storage.done"), { kind: "ok" });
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

/**
 * Ask before clearing, then call the server.
 * @param {Object} options - what to confirm.
 * @param {string} options.title - the dialog title.
 * @param {string} options.what - what goes.
 * @param {string} options.label - the confirm button.
 * @param {string} options.path - the clear route.
 * @param {Object} [options.body] - the JSON body of the request.
 * @param {string} [options.note] - the line under what goes (by default: the app makes it again).
 * @param {Function} options.done - called after a successful clear (to read the lists again).
 */
function confirmClear({ title, what, label, path, body, note, done }) {
  const error = el("p", { class: "field-error", role: "alert" });
  const content = el(
    "div",
    {},
    el("p", { text: what }),
    el("p", { class: "muted", text: note ?? t("ui.storage.confirm.rebuilt") }),
    error,
  );
  openDialog({ title, body: content, actions: [{ label, kind: "danger", onClick: () => runClear({ path, body, error, done }) }] });
}

/**
 * Draw the embeddings block.
 * @param {Object} data - the `embeddings` part of `GET /api/cache`.
 * @param {boolean} busy - whether a job runs (the buttons stay off).
 * @param {Function} reload - read the lists again.
 * @param {string[]} paths - the folders of the cache.
 * @returns {HTMLElement} the block.
 */
function embeddingsBlock(data, busy, reload, paths) {
  const rows = data.projects.filter((project) => project.vectors > 0);
  const all = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-storage": "clear-embeddings",
    text: t("ui.storage.clear_all"),
    disabled: busy || data.vectors === 0,
    onclick: () =>
      confirmClear({
        title: t("ui.storage.embeddings.confirm_all"),
        what: t("ui.storage.embeddings.what_all", { count: data.vectors }),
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
          label: t("ui.storage.clear"),
          path: "/api/cache/embeddings/clear",
          body: { project: project.id },
          done: reload,
        }),
    });
    list.append(line(project.name, t("ui.storage.vectors", { count: project.vectors }), button));
  }
  return el(
    "div",
    { class: "storage-block", "data-storage-block": "embeddings" },
    el("div", { class: "storage-head" }, el("h4", { text: t("ui.storage.embeddings.title") }), all),
    el("p", { class: "muted", text: t("ui.storage.embeddings.help") }),
    pathLine(paths),
    data.vectors === 0
      ? el("p", { class: "storage-empty", text: t("ui.storage.empty") })
      : el("p", { class: "storage-total", text: t("ui.storage.vectors", { count: data.vectors }) }),
    list,
  );
}

/**
 * Build the button that hashes the downloaded weights again and deletes the damaged ones.
 * @param {boolean} disabled - whether it stays off (a job runs, or nothing was downloaded).
 * @param {Function} reload - read the lists again.
 * @returns {HTMLElement} the button.
 */
function verifyButton(disabled, reload) {
  const button = el("button", { type: "button", class: "btn btn-secondary", "data-storage": "verify-weights", text: t("ui.storage.weights.verify"), disabled });
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      const answer = await api("/api/storage/weights/verify", { method: "POST", body: {}, quiet: true });
      const damaged = answer.damaged ?? 0;
      showToast(damaged === 0 ? t("ui.storage.weights.intact") : t("ui.storage.weights.damaged", { count: damaged }), { kind: damaged === 0 ? "ok" : "info" });
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      showToast(errorText(failure), { kind: "error" });
    }
    reload();
  });
  return button;
}

/**
 * Say what one weights file is: its pinned revision and the versions that need it.
 * @param {{revision: (string|null), versions: Array<{project_name: string, type: string, number: number}>}} file - one
 *   file of the `weights` part of `GET /api/cache`.
 * @returns {string} the words, empty when the file has neither.
 */
export function weightsDetail(file) {
  const versions = file.versions ?? [];
  const names = versions.slice(0, SHOWN_VERSIONS).map((version) => `${version.project_name} · ${t(`ui.type.${version.type}.chip`)} ${t("ui.learn.info.model_name", { model: version.number })}`);
  if (versions.length > SHOWN_VERSIONS) {
    names.push(t("ui.storage.weights.more", { count: versions.length - SHOWN_VERSIONS }));
  }
  return [file.revision ? t("ui.storage.weights.revision", { revision: file.revision.slice(0, REVISION_DIGITS) }) : "", names.length > 0 ? t("ui.storage.weights.needed_by", { versions: names.join(", ") }) : ""].filter(Boolean).join(" · ");
}

/**
 * Draw the weights block.
 * @param {Object} data - the `weights` part of `GET /api/cache`.
 * @param {boolean} busy - whether a job runs.
 * @param {Function} reload - read the lists again.
 * @param {string[]} paths - the folders of the cache.
 * @returns {HTMLElement} the block.
 */
function weightsBlock(data, busy, reload, paths) {
  const unused = data.files.filter((file) => !file.used);
  const button = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-storage": "clear-weights",
    text: t("ui.storage.weights.clear"),
    disabled: busy || unused.length === 0,
    onclick: () =>
      confirmClear({
        title: t("ui.storage.weights.confirm"),
        what: t("ui.storage.weights.what", { count: unused.length }),
        label: t("ui.storage.weights.delete"),
        path: "/api/storage/weights/clear",
        done: reload,
      }),
  });
  const list = el("ul", { class: "storage-list" });
  for (const file of data.files) {
    list.append(line(file.network, weightsDetail(file), null, file.used ? t("ui.storage.weights.used") : t("ui.storage.weights.unused")));
  }
  return el(
    "div",
    { class: "storage-block", "data-storage-block": "weights" },
    el("div", { class: "storage-head" }, el("h4", { text: t("ui.storage.weights.title") }), el("div", { class: "storage-actions" }, verifyButton(busy || data.files.length === 0, reload), button)),
    el("p", { class: "muted", text: t("ui.storage.weights.help") }),
    pathLine(paths),
    data.files.length === 0
      ? el("p", { class: "storage-empty", text: t("ui.storage.weights.empty") })
      : el("p", { class: "storage-total", text: t("ui.storage.weights.counts", { used: data.files.length - unused.length, unused: unused.length }) }),
    list,
  );
}

/**
 * Draw the setting that clears the weights no version needs after each learning (off by default, saved on change).
 * @param {boolean} on - the saved value.
 * @returns {HTMLElement} the row.
 */
function autoClearRow(on) {
  const input = el("input", { type: "checkbox", id: "storage-auto-clear", "aria-describedby": "storage-auto-clear-hint", checked: on });
  input.addEventListener("change", async () => {
    try {
      await api("/api/storage/settings", { method: "PUT", body: { clear_weights_after_learning: input.checked }, quiet: true });
      showToast(t("ui.storage.auto_clear.saved"), { kind: "ok" });
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      input.checked = !input.checked;
      showToast(errorText(failure), { kind: "error" });
    }
  });
  return el(
    "div",
    { class: "labeled-listed", "data-storage": "auto-clear" },
    el("label", { class: "check", for: input.id }, input, el("span", { text: t("ui.storage.auto_clear.label") })),
    el("p", { class: "muted", id: "storage-auto-clear-hint", text: t("ui.storage.auto_clear.hint") }),
  );
}

/**
 * Draw the block of a cache that is a folder of the app (install cache, model library caches, thumbnails).
 * @param {string} kind - `pip`, `hub`, `thumbs` or `runs` (the allowlist of `POST /api/storage/{kind}/clear`).
 * @param {boolean} hasContent - whether the cache holds anything.
 * @param {boolean} busy - whether a job runs.
 * @param {Function} reload - read the lists again.
 * @param {string[]} paths - the folders of the cache.
 * @param {number} [files=0] - how many files it holds (`files` of `GET /api/storage`).
 * @returns {HTMLElement} the block.
 */
function folderBlock(kind, hasContent, busy, reload, paths, files = 0) {
  const button = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-storage": `clear-${kind}`,
    "aria-label": t(`ui.storage.kind.${kind}.confirm`),
    text: t("ui.storage.clear"),
    disabled: busy || !hasContent,
    onclick: () =>
      confirmClear({
        title: t(`ui.storage.kind.${kind}.confirm`),
        what: t(`ui.storage.kind.${kind}.what`),
        label: t("ui.storage.clear"),
        path: `/api/storage/${kind}/clear`,
        done: reload,
      }),
  });
  return el(
    "div",
    { class: "storage-block", "data-storage-block": kind },
    el("div", { class: "storage-head" }, el("h4", { text: t(`ui.storage.kind.${kind}.title`) }), button),
    el("p", { class: "muted", text: t(`ui.storage.kind.${kind}.help`) }),
    pathLine(paths),
    el("p", { class: hasContent ? "muted" : "storage-empty", text: hasContent ? t("ui.storage.holds", { count: files, shown: formatNumber(files) }) : t("ui.storage.empty") }),
  );
}

/**
 * Draw the block of the trash: the deleted projects stay there until they are restored or deleted for good.
 * @param {boolean} hasContent - whether the trash holds anything.
 * @param {boolean} busy - whether a job runs.
 * @param {Function} reload - read the lists again.
 * @param {string[]} paths - the trash folder.
 * @returns {HTMLElement} the block.
 */
function trashBlock(hasContent, busy, reload, paths) {
  const button = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-storage": "clear-trash",
    text: t("ui.trash.empty"),
    disabled: busy || !hasContent,
    onclick: () =>
      confirmClear({
        title: t("ui.trash.confirm.all_title"),
        what: t("ui.storage.trash.what"),
        label: t("ui.trash.empty"),
        path: "/api/storage/trash/clear",
        note: t("ui.trash.confirm.final"),
        done: reload,
      }),
  });
  return el(
    "div",
    { class: "storage-block", "data-storage-block": "trash" },
    el("div", { class: "storage-head" }, el("h4", { text: t("ui.storage.trash.title") }), button),
    el("p", { class: "muted", text: t("ui.storage.trash.help") }),
    pathLine(paths),
    hasContent ? null : el("p", { class: "storage-empty", text: t("ui.trash.none") }),
    el("p", {}, el("a", { href: "#/settings/trash", "data-storage": "open-trash", text: t("ui.storage.trash.open") })),
  );
}

/**
 * Read everything and draw it again.
 * @param {Object} state - the card: `body`, `componentsBody`, `aborter` and `reload` (this function, for the blocks).
 * @returns {Promise<void>} resolves when drawn.
 */
async function loadStorage(state) {
  const { body, componentsBody, reload } = state;
  state.aborter.abort();
  state.aborter = new AbortController();
  let report;
  let storage;
  let settings;
  try {
    [report, storage, settings] = await Promise.all([api("/api/cache", { quiet: true }), api("/api/storage", { quiet: true }), api("/api/storage/settings", { quiet: true })]);
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    clear(body);
    body.append(el("p", { class: "field-error", role: "alert", text: errorText(failure) }));
    return;
  }
  const busy = Boolean(report.busy);
  const sections = await componentSections({ reload, signal: state.aborter.signal });
  clear(body);
  if (busy) {
    body.append(el("p", { class: "notice-note", role: "status", text: t("ui.storage.busy", { reason: reasonText(report.busy) }) }));
  }
  if (componentsBody === null) {
    body.append(...sections);
  } else {
    componentsBody.replaceChildren(...sections);
  }
  body.append(
    el("h3", { class: "storage-section", text: t("ui.storage.caches.title") }),
    el("p", { class: "muted", text: t("ui.storage.caches.help") }),
    weightsBlock(report.weights, busy, reload, storage.paths.weights),
    autoClearRow(settings.clear_weights_after_learning),
    ...FOLDER_CACHES.map((kind) => folderBlock(kind, storage.caches[kind], busy, reload, storage.paths[kind], storage.files?.[kind])),
    embeddingsBlock(report.embeddings, busy, reload, storage.paths.embeddings),
    folderBlock("thumbs", storage.caches.thumbs, busy, reload, storage.paths.thumbs, storage.files?.thumbs),
    folderBlock("runs", storage.caches.runs, busy, reload, storage.paths.runs, storage.files?.runs),
    trashBlock(storage.caches.trash, busy, reload, storage.paths.trash),
  );
}

/**
 * Draw again in the new language; stop listening once the card left the page.
 * @param {Object} state - the card (see `loadStorage`), with `card` and `redraw` (this function as a listener) too.
 */
function redrawStorage(state) {
  if (state.card.isConnected) {
    state.reload();
  } else {
    state.aborter.abort();
    document.removeEventListener("cl:language", state.redraw);
  }
}

/**
 * Fill the card: the components, then the caches. The components go in a card of their own when one is given.
 * @param {HTMLElement} card - the card element of the Settings page.
 * @param {HTMLElement|null} [componentsBody] - where the components are drawn (null: in the card, above the caches).
 * @returns {Promise<void>} resolves when drawn.
 */
export async function showStorage(card, componentsBody = null) {
  const state = { card, componentsBody, body: card.querySelector("[data-storage-body]"), aborter: new AbortController() };
  state.reload = () => loadStorage(state);
  state.redraw = () => redrawStorage(state);
  document.addEventListener("cl:language", state.redraw);
  await state.reload();
}
