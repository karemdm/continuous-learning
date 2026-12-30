/**
 * The "Components and caches" card of the application Settings: the environment of the models and the installed
 * components (`components-card.js`), then the data folder of the app with its Copy path button, the caches and the
 * buttons that clear what the app can rebuild (the weights no version uses, the install cache, the model library caches, the embeddings of one project or of all,
 * the thumbnails), and the setting that clears the weights no version needs after each learning. Every clear asks
 * first and is refused by the server while a job runs. Each block keeps its folder behind a Copy path button; the
 * trash of deleted projects comes last, with how many projects it holds, Empty the trash and a link to the Trash
 * tab (`trash-page.js`). A folder cache says how many files it holds; nothing here shows a size.
 * @module components/storage-card
 */

import { ApiError, api, errorText, reasonText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { formatNumber } from "../shell/format.js";
import { clear, el } from "../shell/dom.js";
import { localized } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { showToast } from "../shell/toast.js";
import { componentSections } from "./components-card.js";
import { SHOWN_EVENT } from "./settings-sections.js";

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
 * Copy the folder (or folders, one per line) of a cache and say so.
 * @param {string[]} paths - the absolute paths.
 */
function copyPaths(paths) {
  const said = () => showToast(t("ui.storage.copied"), { kind: "ok" });
  navigator.clipboard?.writeText(paths.join("\n")).then(said, () => undefined);
}

/**
 * Build the Copy path button of a cache: the folder stays out of sight, for whoever needs it.
 * @param {string[]} paths - the absolute paths.
 * @param {string} name - the title of the cache, so each button of the page has its own name.
 * @returns {HTMLElement} the button.
 */
function pathButton(paths, name) {
  const title = paths.join("\n");
  const label = t("ui.storage.copy_path");
  const ariaLabel = t("ui.storage.copy_path_of", { name });
  return el("button", { type: "button", class: "btn btn-tertiary", "data-storage-path": "", title, "aria-label": ariaLabel, onclick: () => copyPaths(paths) }, icon("copy"), el("span", { text: label }));
}

/**
 * Build the line under a cache with its Copy path button.
 * @param {string[]} paths - the absolute paths.
 * @param {string} name - the title of the cache.
 * @returns {HTMLElement} the line.
 */
function pathLine(paths, name) {
  return el("div", { class: "storage-links" }, pathButton(paths, name));
}

/**
 * Call the clear route of a confirmed dialog.
 * @param {Object} options - what to send and where to show a refusal.
 * @param {string} options.path - the clear route (with its query).
 * @param {HTMLElement} options.error - the line that shows the refusal.
 * @param {Function} options.done - called after a successful clear.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function runClear({ path, error, done }) {
  try {
    await api(path, { method: "POST", body: {}, quiet: true });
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
 * @param {string} options.path - the clear route (with its query).
 * @param {string} [options.note] - the line under what goes (by default: the app makes it again).
 * @param {Function} options.done - called after a successful clear (to read the lists again).
 */
function confirmClear({ title, what, label, path, note, done }) {
  const error = el("p", { class: "field-error", role: "alert" });
  const content = el(
    "div",
    {},
    el("p", { text: what }),
    el("p", { class: "muted", text: note ?? t("ui.storage.confirm.rebuilt") }),
    error,
  );
  openDialog({ title, body: content, actions: [{ label, kind: "danger", onClick: () => runClear({ path, error, done }) }] });
}

/**
 * Draw the embeddings block.
 * @param {Object} data - the `embeddings` part of `GET /api/storage`.
 * @param {boolean} busy - whether a job runs (the buttons stay off).
 * @param {Function} reload - read the lists again.
 * @param {string[]} paths - the folders of the cache.
 * @returns {HTMLElement} the block.
 */
function embeddingsBlock(data, busy, reload, paths) {
  const rows = data.projects.filter((project) => project.vectors > 0);
  // one project holding the whole cache: its line would repeat the total and Clear all
  const listed = rows.length === 1 && rows[0].vectors === data.vectors ? [] : rows;
  const all = el("button", {
    type: "button",
    class: "btn btn-secondary",
    "data-storage": "clear-embeddings",
    "aria-label": t("ui.storage.embeddings.confirm_all"),
    text: t("ui.storage.clear"),
    disabled: busy || data.vectors === 0,
    onclick: () =>
      confirmClear({
        title: t("ui.storage.embeddings.confirm_all"),
        what: t("ui.storage.embeddings.what_all", { count: data.vectors }),
        label: t("ui.storage.clear"),
        path: "/api/storage/embeddings/clear",
        done: reload,
      }),
  });
  const list = el("ul", { class: "storage-list" });
  for (const project of listed) {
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
          path: `/api/storage/embeddings/clear?project=${encodeURIComponent(project.id)}`,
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
    data.vectors === 0
      ? el("p", { class: "storage-empty", text: t("ui.storage.empty") })
      : el("p", { class: "storage-total", text: t("ui.storage.vectors", { count: data.vectors }) }),
    list,
    pathLine(paths, t("ui.storage.embeddings.title")),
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
 * Name what needs one weights file: the click-to-segment tool of Label, then the first versions and how many more.
 * @param {{tool: boolean, versions: Array<{project_name: string, type: string, number: number}>}} file - one file of
 *   the `weights` part of `GET /api/storage`.
 * @returns {string} "Needed by ...", empty when nothing needs the file.
 */
export function weightsDetail(file) {
  const versions = file.versions ?? [];
  const names = versions.slice(0, SHOWN_VERSIONS).map((version) => `${version.project_name} · ${t(`ui.type.${version.type}.chip`)} ${t("ui.learn.info.model_name", { model: version.number })}`);
  if (versions.length > SHOWN_VERSIONS) {
    names.push(t("ui.storage.weights.more", { count: versions.length - SHOWN_VERSIONS }));
  }
  if (file.tool) {
    names.unshift(t("ui.storage.weights.label_tool"));
  }
  return names.length > 0 ? t("ui.storage.weights.needed_by", { versions: names.join(", ") }) : "";
}

/**
 * Map the weights files of the catalogue to the names the Models page shows ("DINOv2 ViT-S/14").
 * @param {Array<Object>} families - the family catalogue.
 * @returns {Map<string, string>} the label of each `<component>-<variant>` file name.
 */
function weightsLabels(families) {
  const labels = new Map();
  for (const family of families) {
    for (const variant of family.variants ?? []) {
      const weights = variant.weights;
      if (weights?.label) {
        labels.set(`${weights.component}-${weights.variant}`, weights.label);
      }
    }
  }
  return labels;
}

/**
 * Draw one weights file: its name and state, under them the versions that need it, and its revision in Details.
 * @param {Object} file - one file of the `weights` part of `GET /api/storage`.
 * @param {Map<string, string>} labels - the names of the catalogue (`weightsLabels`).
 * @returns {HTMLElement} the `<li>`.
 */
function weightsLine(file, labels) {
  const needed = weightsDetail(file);
  const named = localized(file.label) || labels.get(file.network) || "";
  return el(
    "li",
    { class: "storage-row weights-row" },
    el("span", { class: "storage-name" }, el("span", { text: named || file.network }), el("span", { class: "badge", text: file.used ? t("ui.storage.weights.used") : t("ui.storage.weights.unused") })),
    needed ? el("span", { class: "storage-detail", text: needed }) : null,
    named ? el("span", { class: "storage-detail muted", text: file.network }) : null,
    file.revision ? el("details", {}, el("summary", { text: t("ui.components.details") }), el("p", { class: "muted", text: t("ui.storage.weights.revision", { revision: file.revision.slice(0, REVISION_DIGITS) }) })) : null,
  );
}

/**
 * Draw the weights block.
 * @param {Object} data - the `weights` part of `GET /api/storage`.
 * @param {boolean} busy - whether a job runs.
 * @param {Function} reload - read the lists again.
 * @param {string[]} paths - the folders of the cache.
 * @param {Map<string, string>} labels - the names of the catalogue (`weightsLabels`).
 * @returns {HTMLElement} the block.
 */
function weightsBlock(data, busy, reload, paths, labels) {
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
        note: t("ui.storage.weights.note"),
        label: t("ui.storage.weights.delete"),
        path: "/api/storage/weights/clear",
        done: reload,
      }),
  });
  const list = el("ul", { class: "storage-list" });
  for (const file of data.files) {
    list.append(weightsLine(file, labels));
  }
  return el(
    "div",
    { class: "storage-block", "data-storage-block": "weights" },
    el("div", { class: "storage-head" }, el("h4", { text: t("ui.storage.weights.files") }), el("div", { class: "storage-actions" }, verifyButton(busy || data.files.length === 0, reload), button)),
    data.files.length === 0
      ? el("p", { class: "storage-empty", text: t("ui.storage.weights.empty") })
      : el("p", { class: "storage-total", text: t("ui.storage.weights.counts", { used: data.files.length - unused.length, unused: unused.length }) }),
    list,
    pathLine(paths, t("ui.storage.weights.title")),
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
    el("p", { class: hasContent ? "muted" : "storage-empty", text: hasContent ? t("ui.storage.holds", { count: files, shown: formatNumber(files) }) : t("ui.storage.empty") }),
    pathLine(paths, t(`ui.storage.kind.${kind}.title`)),
  );
}

/**
 * Draw the block of the trash: the deleted projects stay there until they are restored or deleted for good.
 * @param {number} count - how many deleted projects it holds.
 * @param {boolean} hasContent - whether the trash folder holds anything.
 * @param {boolean} busy - whether a job runs.
 * @param {Function} reload - read the lists again.
 * @param {string[]} paths - the trash folder.
 * @returns {HTMLElement} the block.
 */
function trashBlock(count, hasContent, busy, reload, paths) {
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
    count === 0
      ? el("p", { class: "storage-empty", text: t("ui.trash.none") })
      : el("p", { class: "storage-total", text: t(`ui.trash.count.${count === 1 ? "one" : "other"}`, { count: formatNumber(count) }) }),
    el(
      "div",
      { class: "storage-links" },
      el("a", { href: "#/settings/trash", "data-storage": "open-trash", text: t("ui.storage.trash.open") }),
      pathButton(paths, t("ui.storage.trash.title")),
    ),
  );
}

/**
 * Build the line that says a read failed, with Try again.
 * @param {ApiError} failure - what the API said.
 * @param {Function} retry - read everything again.
 * @returns {HTMLElement} the block.
 */
function failureBlock(failure, retry) {
  return el(
    "div",
    { class: "storage-failure" },
    el("p", { class: "field-error", role: "alert", text: errorText(failure) }),
    el("button", { type: "button", class: "btn btn-secondary btn-sm", "data-storage": "retry", text: t("ui.retry"), onclick: retry }),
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
  let storage;
  let settings;
  let trash;
  let catalogue;
  try {
    [storage, settings, trash, catalogue] = await Promise.all(["/api/storage", "/api/storage/settings", "/api/trash", "/api/families"].map((path) => api(path, { quiet: true })));
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    clear(body);
    body.append(failureBlock(failure, reload));
    componentsBody?.replaceChildren(failureBlock(failure, reload));  // its tab shares the reads, so it says so too
    return;
  }
  const busy = Boolean(storage.busy);
  const sections = await componentSections({ reload, signal: state.aborter.signal });
  clear(body);
  if (busy) {
    body.append(el("p", { class: "notice-note", role: "status", text: t("ui.storage.busy", { reason: reasonText(storage.busy) }) }));
  }
  if (componentsBody === null) {
    body.append(...sections);
  } else {
    componentsBody.replaceChildren(...sections);
  }
  body.append(
    el("h3", { class: "storage-section", text: t("ui.storage.home.title") }),
    el("p", { class: "muted", text: t("ui.storage.home.help") }),
    pathLine(storage.paths.home, t("ui.storage.home.title")),
    el("h3", { class: "storage-section", text: t("ui.storage.caches.title") }),
    el("p", { class: "muted", text: t("ui.storage.caches.help") }),
    ...FOLDER_CACHES.map((kind) => folderBlock(kind, storage.caches[kind], busy, reload, storage.paths[kind], storage.files?.[kind])),
    embeddingsBlock(storage.embeddings, busy, reload, storage.paths.embeddings),
    folderBlock("thumbs", storage.caches.thumbs, busy, reload, storage.paths.thumbs, storage.files?.thumbs),
    folderBlock("runs", storage.caches.runs, busy, reload, storage.paths.runs, storage.files?.runs),
    trashBlock(trash.projects.length, storage.caches.trash, busy, reload, storage.paths.trash),
    el("h3", { class: "storage-section", text: t("ui.storage.weights.title") }),
    el("p", { class: "muted", text: t("ui.storage.weights.help") }),
    weightsBlock(storage.weights, busy, reload, storage.paths.weights, weightsLabels(catalogue.families ?? [])),
    autoClearRow(settings.clear_weights_after_learning),
  );
}

/**
 * Fill the card: the components, then the caches. The components go in a card of their own when one is given.
 * @param {HTMLElement} card - the card element of the Settings page.
 * @param {HTMLElement|null} componentsBody - where the components are drawn (null: in the card, above the caches).
 * @param {AbortSignal} signal - aborted when the page is left: the card then stops listening and loading.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function showStorage(card, componentsBody, signal) {
  const state = { card, componentsBody, body: card.querySelector("[data-storage-body]"), aborter: new AbortController() };
  state.reload = () => loadStorage(state);
  document.addEventListener("cl:language", state.reload, { signal });
  card.closest("[data-settings-panel]")?.addEventListener(SHOWN_EVENT, state.reload, { signal });  // a restore in Trash changes the numbers
  signal.addEventListener("abort", () => state.aborter.abort());
  for (const place of [state.body, componentsBody]) {
    place?.replaceChildren(el("p", { class: "muted", role: "status", text: t("ui.loading") }));  // the first read scans the folders
  }
  await state.reload();
}
