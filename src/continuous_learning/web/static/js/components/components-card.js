/**
 * The first sections of the "Components and caches" card of the application Settings: the environment of the
 * models (managed by the app or set outside it, its Python version, Rebuild and Delete), the installed components
 * (one line per extra, "Used by" the families, Remove) and the available ones (`components-available.js`). Every
 * action asks first and says what stops working. Nothing here shows a size, a path or a command.
 * @module components/components-card
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { localized } from "../shell/families.js";
import { formatList } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { pollJob } from "../shell/poll.js";
import { showToast } from "../shell/toast.js";
import { availableBlock, componentFacts, licenceLine, runnable } from "./components-available.js";
import { createRemover, needsEnv } from "./install-extra.js";

const REBUILD = "rebuild";
const DELETE = "delete";
const ENV_JOBS = ["ml_env_rebuild", "ml_env_delete", "ml_env_create"];
const ACTIVE = ["queued", "running"];
/** The help of the installed components by the kind of environment: why the rows can or cannot be removed. */
const HELP_KEYS = {
  managed: "ui.components.help",
  server: "ui.components.help_server",
  external: "ui.components.help_fixed",
};

/** Names of the extras for a person; an extra that is not here shows under its own id. */
const KNOWN_EXTRAS = ["ml", "sam", "mobilesam", "samhq", "onnx", "dfine", "deimv2", "owl", "seggpt", "rfdetr", "segtrain", "segformer", "maskrcnn", "openclip"];
/** The heading of each functionality in the details of a component. */
const KIND_KEYS = {
  anomaly: "ui.components.kind.anomaly",
  classification: "ui.components.kind.classification",
  detection: "ui.components.kind.detection",
  segmentation: "ui.components.kind.segmentation",
  interactive: "ui.components.kind.interactive",
};
/** Families shown in a line before "and N more" (the rest is in the details). */
const SHOWN_FAMILIES = 3;
/** The environment actions: the request, and the key prefix of their texts. */
const ACTIONS = {
  [REBUILD]: { method: "POST", path: "/api/envs/ml/rebuild" },
  [DELETE]: { method: "DELETE", path: "/api/envs/ml" },
};

/**
 * Give the name a person sees for an extra.
 * @param {string} extra - the extra id.
 * @returns {string} the plain name, or the id when the extra has none.
 */
function componentName(extra) {
  return KNOWN_EXTRAS.includes(extra) ? t(`ui.components.name.${extra}`) : extra;
}

/**
 * Tell whether a component line matches what was typed.
 * @param {{extra: string, names: Array<string>}} item - the extra and the names of its families.
 * @param {string} query - the text of the search box.
 * @returns {boolean} true when the query is empty or is found in the component name, the extra id or a family name.
 */
function matchesComponent(item, query) {
  const needle = query.trim().toLowerCase();
  if (!needle) {
    return true;
  }
  return [componentName(item.extra), item.extra, ...item.names].some((text) => text.toLowerCase().includes(needle));
}

/**
 * Group the families of an extra by what they do (detection, segmentation...), in the order of the catalogue.
 * @param {Array<Object>} families - the families of one extra.
 * @returns {Array<{kind: string, names: Array<string>}>} the groups, each with the names of its families; a family
 *   that says no functionality has an empty kind.
 */
function groupFamilies(families) {
  const groups = new Map();
  for (const family of families) {
    const key = family.functionality ?? "";
    groups.set(key, [...(groups.get(key) ?? []), localized(family.name)]);
  }
  return [...groups].map(([kind, names]) => ({ kind, names }));
}

/**
 * Build the body of the question about the environment.
 * @param {string} action - `rebuild` or `delete`.
 * @returns {HTMLElement} the body.
 */
function envDialogBody(action) {
  return el(
    "div",
    { class: "form" },
    el("p", { text: t(`ui.components.env.${action}.body`) }),
    el(
      "ul",
      { class: "learn-consent-facts" },
      el("li", { text: t("ui.components.env.kept") }),
      action === DELETE ? el("li", { text: t("ui.components.env.again") }) : null,
    ),
  );
}

/**
 * Agree to the change: the dialog closes after this answer.
 * @param {{answered: boolean}} s - the answer so far.
 * @param {Function} resolve - settles the question.
 */
function acceptEnvChange(s, resolve) {
  s.answered = true;
  resolve(true);
}

/**
 * Settle the question as refused when the dialog closes without the agreement.
 * @param {{answered: boolean}} s - the answer so far.
 * @param {Function} resolve - settles the question.
 */
function closeEnvDialog(s, resolve) {
  if (!s.answered) {
    resolve(false);
  }
}

/**
 * Open the question about the environment.
 * @param {string} action - `rebuild` or `delete`.
 * @param {Function} resolve - settles the question with true when the person agreed.
 */
function openEnvDialog(action, resolve) {
  const s = { answered: false };
  openDialog({
    title: t(`ui.components.env.${action}.title`),
    body: envDialogBody(action),
    actions: [{ label: t(`ui.components.env.${action}.accept`), kind: "danger", onClick: () => acceptEnvChange(s, resolve) }],
    onClose: () => closeEnvDialog(s, resolve),
  });
}

/**
 * Ask before rebuilding or deleting the environment, saying what stops working.
 * @param {string} action - `rebuild` or `delete`.
 * @returns {Promise<boolean>} true when the person agreed.
 */
function askEnvChange(action) {
  return new Promise((resolve) => openEnvDialog(action, resolve));
}

/**
 * Turn the Install and Remove buttons of the component rows off while the environment changes, with the reason as
 * their tooltip, and back on after.
 * @param {{blocks: Array<HTMLElement>}} lock - the sections with component rows.
 * @param {boolean} busy - whether the environment changes.
 */
function lockRows(lock, busy) {
  for (const block of lock.blocks) {
    for (const button of block.querySelectorAll("[data-component], .install-box > button:not([data-cancel-job])")) {
      button.disabled = busy;
      button.title = busy ? t("ui.components.env_busy") : "";
    }
  }
}

/**
 * Ask the server to cancel the change of the environment being followed.
 * @param {{jobId: string|null, cancel: HTMLElement}} s - the section.
 * @returns {Promise<void>} resolves when the request was answered.
 */
async function cancelEnvJob(s) {
  if (!s.jobId) {
    return;
  }
  s.cancel.disabled = true;
  await api(`/api/jobs/${encodeURIComponent(s.jobId)}/cancel`, { method: "POST", quiet: true }).catch(() => null);
}

/**
 * Mark the change of the environment as running or ended: its buttons, the Cancel button and the component rows.
 * @param {Object} s - the section (see `followEnvJob`).
 * @param {string|null} id - the job that runs, or null when it ended.
 */
function setEnvBusy(s, id) {
  s.jobId = id;
  s.buttons.forEach((button) => { button.disabled = id !== null; });
  s.cancel.hidden = id === null;
  s.cancel.disabled = false;
  s.onBusy(id !== null);
}

/**
 * Follow a job of the environment until it ends.
 * @param {{status: HTMLElement, buttons: HTMLElement[], cancel: HTMLElement, signal: AbortSignal, reload: Function,
 *   onBusy: Function}} s - the section.
 * @param {string} id - the job id.
 * @param {string} action - `rebuild` or `delete`, for the words.
 * @returns {Promise<void>} resolves when the job ended or the page was left.
 */
async function followEnvJob(s, id, action) {
  setEnvBusy(s, id);
  s.status.textContent = t(`ui.components.env.${action}.running`);
  const job = await pollJob(id, (update) => { s.status.textContent = update.state === "queued" ? t("ui.models.install.queued") : t(`ui.components.env.${action}.running`); }, s.signal).catch(() => null);
  if (job === null || s.signal.aborted) {
    return;
  }
  if (job.state === "done") {
    showToast(t(`ui.components.env.${action}.done`), { kind: "success" });
    s.reload();
    return;
  }
  setEnvBusy(s, null);
  s.status.textContent = job.state === "failed" ? codeText(job.error_code ?? "unknown", job.error_params ?? {}) : t("ui.components.env.cancelled");
}

/**
 * Ask, then queue the change.
 * @param {{status: HTMLElement}} s - the section (see `followEnvJob`).
 * @param {string} action - `rebuild` or `delete`.
 * @returns {Promise<void>} resolves when the change was queued and followed, or refused.
 */
async function changeEnv(s, action) {
  s.status.textContent = "";
  if (!(await askEnvChange(action))) {
    return;
  }
  try {
    const { method, path } = ACTIONS[action];
    const job = await api(path, { method, body: { consent: true }, quiet: true });
    await followEnvJob(s, job.id, action);
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    s.status.textContent = errorText(failure);
  }
}

/**
 * Choose the note under the kind of an environment the app does not manage.
 * @param {Object} env - the `ml` part of `GET /api/envs`.
 * @returns {string} the key: the Python of the server that already has components added outside the app has its
 *   own note (new ones go there too and none is removed here); else the note of the kind.
 */
function envNoteKey(env) {
  return env.kind === "server" && !needsEnv({ ml: env }) ? "ui.components.env.note.server_filled" : `ui.components.env.note.${env.kind}`;
}

/**
 * Draw the environment section.
 * @param {Object} env - the `ml` part of `GET /api/envs`.
 * @param {Object} options - how it works.
 * @param {Function} options.reload - read everything again.
 * @param {AbortSignal} options.signal - stops following a job when the page is left.
 * @param {Function} [options.onBusy] - called with true while a change of the environment runs, false after.
 * @returns {HTMLElement} the section.
 */
function envBlock(env, { reload, signal, onBusy = () => undefined }) {
  const status = el("p", { class: "install-status", role: "status" });
  const managed = env.kind === "managed";
  const buttons = [];
  const s = { status, buttons, signal, reload, onBusy, jobId: null };
  s.cancel = el("button", { type: "button", class: "btn btn-ghost btn-sm", "data-cancel-job": "", hidden: true, text: t("ui.activity.cancel"), onclick: () => cancelEnvJob(s) });

  const actions = el("div", { class: "env-actions" });
  if (managed) {
    for (const action of [REBUILD, DELETE]) {
      const button = el("button", { type: "button", class: "btn btn-secondary", "data-env": action, text: t(`ui.components.env.${action}.button`), onclick: () => changeEnv(s, action) });
      buttons.push(button);
      actions.append(button);
    }
  }
  api("/api/jobs", { quiet: true })
    .then((answer) => answer.jobs.find((job) => ENV_JOBS.includes(job.kind) && ACTIVE.includes(job.state)))
    .then((job) => (job && !signal.aborted && job.kind !== "ml_env_create" ? followEnvJob(s, job.id, job.kind === "ml_env_delete" ? DELETE : REBUILD) : undefined))
    .catch(() => undefined);
  return el(
    "div",
    { class: "storage-block", "data-storage-block": "env" },
    el("div", { class: "storage-head" }, el("h3", { text: t("ui.components.env.title") }), actions),
    el("p", { class: "muted", text: t("ui.components.env.help") }),
    el(
      "dl",
      { class: "env-facts" },
      el("dt", { text: t("ui.components.env.kind") }),
      el("dd", { "data-env-kind": env.kind, text: t(`ui.components.env.kind.${env.kind}`) }),
      el("dt", { text: t("ui.components.env.python") }),
      el("dd", { text: env.python || t("ui.components.env.unknown") }),
    ),
    managed ? null : el("p", { class: "muted", "data-env-note": "", text: t(envNoteKey(env)) }),
    el("div", { class: "env-status" }, status, s.cancel),
  );
}

/**
 * Draw one installed component.
 * @param {{extra: string, families: Array<Object>, removable: boolean, sharedWith: Array<string>}} item - the extra,
 *   the families that use it, whether the app can remove it and, when not, the installed extras that share its packages.
 * @param {Object} options - how it works.
 * @param {boolean} options.managed - whether the environment is the app's (only then can a component be removed).
 * @param {Array<Object>} options.catalogue - every family (the removal names the ones that share the extra).
 * @param {Function} options.reload - read everything again.
 * @param {AbortSignal} options.signal - stops following a job when the page is left.
 * @param {{licences: Array<string>, source: string}} options.facts - the licences and source of what it installs.
 * @returns {HTMLElement} the `<li>`.
 */
function componentRow(item, { managed, catalogue, reload, signal, facts }) {
  const name = componentName(item.extra);
  const names = runnable(item.families).map((family) => localized(family.name));
  const status = el("span", { class: "install-status", role: "status" });
  const shown = names.slice(0, SHOWN_FAMILIES).join(", ");
  const usedBy =
    names.length === 0
      ? t("ui.components.nobody")
      : names.length > SHOWN_FAMILIES
        ? t("ui.components.used_by_more", { names: shown, count: names.length - SHOWN_FAMILIES })
        : t("ui.components.used_by", { names: shown });
  const detail = el("details", { class: "muted" }, el("summary", { text: t("ui.components.details") }), el("p", { text: t("ui.components.technical", { extra: item.extra }) }));
  for (const { kind, names: inKind } of groupFamilies(item.families)) {
    detail.append(el("p", {}, kind ? el("strong", { text: KIND_KEYS[kind] ? t(KIND_KEYS[kind]) : kind }) : null, el("span", { text: `${kind ? ": " : ""}${inKind.join(", ")}` })));
  }
  const remover = createRemover({ extra: item.extra, name, families: catalogue, status, onRemoved: reload, signal, component: true });
  const removable = managed && item.removable;
  const button = removable
    ? el("button", { type: "button", class: "btn btn-secondary", "data-component": "remove", "aria-label": t("ui.components.remove_aria", { name }), text: t("ui.models.remove.button"), onclick: remover.remove })
    : null;
  if (removable) {
    remover.bind(button);
    remover.resume();
  }
  const shared = managed && !removable && item.sharedWith.length > 0 ? el("span", { class: "muted", "data-component-shared": "", text: t("ui.components.shared", { names: formatList(item.sharedWith.map(componentName)) }) }) : null;
  return el(
    "li",
    { class: "storage-row component-row", "data-extra": item.extra },
    el("span", { class: "storage-name" }, el("span", { class: "component-name", text: name }), el("span", { class: "muted", text: usedBy }), shared, licenceLine(facts), detail, status),
    button ? el("span", { class: "remove-box" }, button, remover.cancel) : null,
  );
}

/**
 * Draw the installed components with a search box, ready for many families.
 * @param {Object} env - the `ml` part of `GET /api/envs`.
 * @param {Array<Object>} catalogue - the families of the catalogue.
 * @param {Object} options - how it works.
 * @param {Function} options.reload - read everything again.
 * @param {AbortSignal} options.signal - stops following a job when the page is left.
 * @returns {HTMLElement} the section.
 */
function componentsBlock(env, catalogue, { reload, signal }) {
  const items = env.extras.map((extra) => ({
    extra: extra.id,
    families: catalogue.filter((family) => extra.families.includes(family.id)),
    removable: Boolean(extra.removable),
    sharedWith: extra.shared_with ?? [],
  })).sort((a, b) => componentName(a.extra).localeCompare(componentName(b.extra)));
  const list = el("ul", { class: "storage-list", "data-component-list": "" });
  const empty = el("p", { class: "storage-empty", text: t("ui.components.empty") });
  const none = el("p", { class: "storage-empty", hidden: true, role: "status", text: t("ui.components.no_match") });
  const rows = items.map((item) => ({ item, node: componentRow(item, { managed: env.kind === "managed", catalogue, reload, signal, facts: componentFacts(env, item.extra) }) }));
  list.append(...rows.map((row) => row.node));
  const search = el("input", { type: "search", class: "input", "data-component-search": "", "aria-label": t("ui.components.search"), placeholder: t("ui.components.search") });
  search.addEventListener("input", () => {
    let visible = 0;
    for (const { item, node } of rows) {
      const match = matchesComponent({ extra: item.extra, names: item.families.map((family) => localized(family.name)) }, search.value);
      node.hidden = !match;
      visible += match ? 1 : 0;
    }
    none.hidden = visible > 0;
  });
  const many = items.length > SHOWN_FAMILIES || items.some((item) => item.families.length > SHOWN_FAMILIES);
  return el(
    "div",
    { class: "storage-block", "data-storage-block": "components" },
    el("div", { class: "storage-head" }, el("h3", { text: t("ui.components.title") })),
    el("p", { class: "muted", text: t(HELP_KEYS[env.kind] ?? HELP_KEYS.external) }),
    items.length === 0 ? empty : el("div", {}, many ? search : null, list, none),
  );
}

/**
 * Read the environment and the catalogue and draw the two sections.
 * @param {Object} options - how it works.
 * @param {Function} options.reload - read everything again (after a change).
 * @param {AbortSignal} options.signal - stops following a job when the page is left.
 * @returns {Promise<Array<HTMLElement>>} the sections; one line with the reason when they could not be read.
 */
export async function componentSections({ reload, signal }) {
  try {
    const [envs, families] = await Promise.all([api("/api/envs", { quiet: true }), api("/api/families", { quiet: true })]);
    const catalogue = families.families ?? [];
    const lock = { blocks: [] };
    const env = envBlock(envs.ml, { reload, signal, onBusy: (busy) => lockRows(lock, busy) });
    const available = availableBlock(envs.ml, catalogue, { nameOf: componentName, reload, signal });
    lock.blocks.push(componentsBlock(envs.ml, catalogue, { reload, signal }), ...(available ? [available] : []));
    return [env, ...lock.blocks];
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    return [el("p", { class: "field-error", role: "alert", text: errorText(failure) })];
  }
}
