/**
 * The image search by text of Data (the Images grid and Curation): a box where the person describes what to find
 * ("a red flower", "night photo"), the backbone that reads it when more than one can, and one status line under it.
 * Enter searches, Esc clears. The server ranks the images by the cosine between the text and the stored image
 * embeddings of the backbone; when images lack an embedding, or the text was never read, it queues the
 * `text_search` job and the line follows it (waiting in the queue, its step and how far), asking first when weights
 * must be downloaded. The ranked ids go to the screen, which shows them as its own filter or selection: this
 * module never draws a grid. No language model is used, and the line says so honestly: it finds what the backbone
 * knows and works best on natural photos.
 * @module components/text-search
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { currentLanguage, t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { askConsent } from "./learn-consent.js";
import { BACKBONE_KEY, QUERY_MAX, RESULT_LIMIT, answerLine, backboneName, endLine, jobLine, pickBackbone, preparationHint } from "./text-search-state.js";

const POLL_MS = 600;
const POLL_TRIES = 2000;  // twenty minutes: the embeddings of a big project take a while on a CPU

/**
 * Create the search.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.idPrefix - the prefix of the ids of its fields (one search per screen).
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @param {Function} options.onResults - called with the ranked ids (best first) and the text searched.
 * @param {Function} options.onClear - called when the person clears the search (Esc, or Enter on an empty box).
 * @param {Function} [options.onOptions] - called with the backbones and the one chosen once they are read; given,
 *   the screen offers the backbones in its own menu and the select of the search stays hidden.
 * @returns {Object} the search: `element` (the box), `status` (the line, placed by the screen), `reset()` (empty it
 *   without calling `onClear`: the screen cleared its filter), `clear()` (empty it and call `onClear` when results
 *   were shown), `pick(component)` (search with another backbone), `say(key, values)` (write a line of the screen),
 *   `text()` (the text of the results shown, "" when none) and `refresh()` (texts again after a language change).
 */
export function createTextSearch({ projectId, idPrefix, signal, onResults, onClear, onOptions = null }) {
  const ts = { projectId, signal, onResults, onClear, onOptions, options: [], chosen: null, line: null, shown: "", generation: 0 };
  ts.select = el("select", { id: `${idPrefix}-backbone`, class: "input text-search-backbone", hidden: true });
  ts.input = el("input", { id: `${idPrefix}-input`, type: "search", class: "input text-search-input", autocomplete: "off", spellcheck: "false", maxlength: String(QUERY_MAX), enterkeyhint: "search" });
  ts.button = el("button", { type: "button", class: "btn btn-secondary btn-sm text-search-go" });
  ts.element = el("div", { class: "text-search", role: "search" }, ts.select, ts.input, ts.button);
  ts.text = el("span", { class: "text-search-text", id: `${idPrefix}-status-text` });
  ts.bar = el("progress", { class: "import-bar text-search-bar", hidden: true, "aria-labelledby": ts.text.id });
  ts.status = el("p", { class: "text-search-status", role: "status", hidden: true }, ts.text, ts.bar);
  ts.input.addEventListener("keydown", (event) => onKey(ts, event));
  ts.input.addEventListener("search", () => ts.input.value === "" && clearSearch(ts));  // the clear button of the browser
  ts.button.addEventListener("click", () => run(ts));
  ts.select.addEventListener("change", () => choose(ts));
  writeTexts(ts);
  loadOptions(ts);
  return {
    element: ts.element,
    status: ts.status,
    reset: () => reset(ts),
    clear: () => clearSearch(ts),
    pick: (component) => pick(ts, component),
    say: (key, values = {}) => say(ts, { key, values }),
    text: () => ts.shown,
    refresh: () => writeTexts(ts),
  };
}

/**
 * Take a key of the box: Enter searches, Esc clears.
 * @param {Object} ts - the state of the search.
 * @param {KeyboardEvent} event - the key.
 */
function onKey(ts, event) {
  if (event.key === "Enter") {
    event.preventDefault();
    run(ts);
  } else if (event.key === "Escape" && (ts.input.value !== "" || ts.shown !== "" || ts.line !== null)) {
    event.preventDefault();
    event.stopPropagation();  // Esc here never clears the selection of the screen behind as well
    clearSearch(ts);
  }
}

/**
 * Write the texts in the language of the screen, the options and the line included.
 * @param {Object} ts - the state of the search.
 */
function writeTexts(ts) {
  ts.input.setAttribute("aria-label", t("ui.text_search.label"));
  ts.input.setAttribute("placeholder", t("ui.text_search.placeholder"));
  ts.input.title = t("ui.text_search.help");
  ts.select.setAttribute("aria-label", t("ui.text_search.backbone"));
  ts.select.title = t("ui.text_search.backbone_help");
  ts.button.textContent = t("ui.text_search.go");
  ts.button.title = t("ui.text_search.help");
  paintOptions(ts);
  paintLine(ts);
}

/**
 * Read the backbones that can search the project and fill the select (shown only when there is a choice).
 * @param {Object} ts - the state of the search.
 * @returns {Promise<void>} resolves when read (a failure leaves the select hidden and the default of the server).
 */
async function loadOptions(ts) {
  try {
    const answer = await api(`/api/projects/${ts.projectId}/search/text/options`, { quiet: true });
    ts.options = answer.options;
    ts.chosen = pickBackbone(answer.options, readSetting(`${BACKBONE_KEY}.${ts.projectId}`), answer.default);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
  paintOptions(ts);
}

/**
 * Fill the select with the backbones, keeping the one chosen.
 * @param {Object} ts - the state of the search.
 */
function paintOptions(ts) {
  const lang = currentLanguage();
  ts.select.replaceChildren(...ts.options.map((option) => el("option", { value: option.component, text: backboneName(option, lang) })));
  ts.select.hidden = ts.onOptions !== null || ts.options.length < 2;
  if (ts.chosen !== null) {
    ts.select.value = ts.chosen;
  }
  ts.onOptions?.(ts.options, ts.chosen);
}

/**
 * Take the backbone chosen: keep it for the project, say what its first search does, and search again with it when
 * results are shown.
 * @param {Object} ts - the state of the search.
 */
function choose(ts) {
  ts.chosen = ts.select.value;
  writeSetting(`${BACKBONE_KEY}.${ts.projectId}`, ts.chosen);
  if (ts.shown !== "") {
    run(ts);
    return;
  }
  const hint = preparationHint(ts.options.find((option) => option.component === ts.chosen) ?? null);
  say(ts, hint);
}

/**
 * Search with another backbone, chosen in the menu of the screen.
 * @param {Object} ts - the state of the search.
 * @param {string} component - the backbone.
 */
function pick(ts, component) {
  ts.select.value = component;
  choose(ts);
}

/**
 * Give the name of the backbone chosen, for the lines.
 * @param {Object} ts - the state of the search.
 * @returns {string} its name ("" before the options are read).
 */
function chosenName(ts) {
  const option = ts.options.find((item) => item.component === ts.chosen);
  return option ? backboneName(option, currentLanguage()) : "";
}

/**
 * Write a line under the box, or hide it.
 * @param {Object} ts - the state of the search.
 * @param {{key: string, values: Object, tone?: string, done?: number, total?: number, text?: string}|null} line - the
 *   line (`text` is a sentence already written, as the text of an error), or null to hide it.
 */
function say(ts, line) {
  ts.line = line;
  paintLine(ts);
}

/**
 * Draw the line kept in the state.
 * @param {Object} ts - the state of the search.
 */
function paintLine(ts) {
  const line = ts.line;
  ts.status.hidden = line === null;
  if (line === null) {
    return;
  }
  ts.text.textContent = line.text ?? t(line.key, { ...line.values, name: chosenName(ts) });
  ts.status.dataset.tone = line.tone ?? "muted";
  ts.status.setAttribute("aria-busy", line.busy ? "true" : "false");
  ts.bar.hidden = !line.busy;
  if (line.total > 0) {
    ts.bar.max = line.total;
    ts.bar.value = Math.min(line.done, line.total);
  } else {
    ts.bar.removeAttribute("value");  // a bar that moves without saying how far
  }
}

/**
 * Empty the box and the line and stop following a job, without calling the screen.
 * @param {Object} ts - the state of the search.
 */
function reset(ts) {
  ts.generation += 1;
  ts.input.value = "";
  ts.shown = "";
  say(ts, null);
}

/**
 * Clear the search and tell the screen.
 * @param {Object} ts - the state of the search.
 */
function clearSearch(ts) {
  const had = ts.shown !== "";
  reset(ts);
  if (had) {
    ts.onClear();
  }
}

/**
 * Search the text of the box: rank the images, or queue the job that prepares them and follow it.
 * @param {Object} ts - the state of the search.
 * @returns {Promise<void>} resolves when the results (or why there are none) are shown.
 */
async function run(ts) {
  const query = ts.input.value.trim();
  if (query === "") {
    if (ts.shown !== "") {
      clearSearch(ts);
    } else {
      say(ts, { key: "ui.text_search.empty", values: {} });
    }
    return;
  }
  ts.generation += 1;
  const mine = ts.generation;
  say(ts, { key: "ui.text_search.searching", values: {}, busy: true });
  let answer = await ask(ts, query, false);
  if (answer?.job && mine === ts.generation) {
    const ended = await follow(ts, answer.job, mine);
    if (mine !== ts.generation) {
      return;
    }
    const failed = endLine(ended);
    if (failed !== null) {
      say(ts, { ...failed, tone: "danger", text: ended?.state === "failed" ? codeText(ended.error_code ?? "unknown", ended.error_params ?? {}) : undefined });
      return;
    }
    loadOptions(ts);  // the counts of embedded images changed
    answer = await ask(ts, query, true);
  }
  if (mine === ts.generation && answer !== null) {
    show(ts, query, answer);
  }
}

/**
 * Show what the search found, or why it found nothing.
 * @param {Object} ts - the state of the search.
 * @param {string} query - the text searched.
 * @param {Object} answer - the answer of the server.
 */
function show(ts, query, answer) {
  const missing = answerLine(answer);
  if (missing !== null) {
    say(ts, missing);
    return;
  }
  ts.shown = query;
  const ids = answer.results.map((row) => row.id);
  say(ts, { key: ids.length > 0 ? "ui.text_search.note" : "ui.text_search.no_results", values: { query } });
  ts.onResults(ids, query);
}

/**
 * Ask the server for the ranking, queuing the job when something is missing and asking for the download first.
 * @param {Object} ts - the state of the search.
 * @param {string} query - the text.
 * @param {boolean} consent - true when the person already agreed to download the weights.
 * @returns {Promise<Object|null>} the answer (with `job` when one was queued), or null when it was refused or failed
 *   (the line then says why).
 */
async function ask(ts, query, consent) {
  const body = { query, component: ts.chosen ?? undefined, consent, limit: RESULT_LIMIT };
  try {
    return await api(`/api/projects/${ts.projectId}/search/text`, { method: "POST", body, quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (error.code === "weights_consent_required" && !consent) {
      const mine = ts.generation;
      const agreed = await askConsent(error.params, "ui.text_search.consent_accept", chosenName(ts));
      if (mine !== ts.generation) {
        return null;
      }
      if (agreed) {
        return ask(ts, query, true);
      }
      say(ts, { key: "ui.text_search.refused", values: {} });
      return null;
    }
    say(ts, { key: "", values: {}, tone: "danger", text: errorText(error) });
    return null;
  }
}

/**
 * Follow a job until it ends, writing its step and how far; a newer search (or leaving the page) stops it.
 * @param {Object} ts - the state of the search.
 * @param {Object} job - the job queued (or the same search already running).
 * @param {number} mine - the generation of this search.
 * @returns {Promise<Object|null>} the ended job, or null when it did not end in the time allowed or was left.
 */
async function follow(ts, job, mine) {
  let current = job;
  for (let tries = 0; tries < POLL_TRIES; tries += 1) {
    if (["done", "failed", "cancelled"].includes(current.state)) {
      return current;
    }
    if (mine !== ts.generation || ts.signal.aborted) {
      return null;
    }
    say(ts, jobLine(current));
    await new Promise((resolve) => window.setTimeout(resolve, POLL_MS));
    try {
      current = await api(`/api/jobs/${current.id}`, { quiet: true });
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
    }
  }
  return null;
}
