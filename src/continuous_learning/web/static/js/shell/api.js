/**
 * Calls to the local API.
 *
 * Every request sends `Accept-Language`, and an error answer `{detail, code, params}` becomes a toast in the
 * current language: the text of `error.<code>` filled with `params`, or the server's `detail` when the code
 * has no text here. The error is also thrown so the caller can stop what it was doing.
 * @module shell/api
 */

import { currentLanguage, hasText, t } from "./i18n.js";
import { showToast } from "./toast.js";

/** An error answer of the API (status 0 means the server could not be reached). */
export class ApiError extends Error {
  /**
   * @param {number} status - HTTP status, or 0 when there was no answer.
   * @param {string} code - the stable error code, for example "name_taken".
   * @param {Object} params - the values the text of the code needs.
   * @param {string} detail - the server's own text, in the language of the request.
   */
  constructor(status, code, params, detail) {
    super(detail || code);
    this.status = status;
    this.code = code;
    this.params = params;
  }
}

/**
 * Put in words why a project is busy (`import`, `ml_train`...), so no internal token reaches a text.
 * @param {string} reason - the reasons joined by a comma, as the server gives them.
 * @returns {string} each reason in words (`ui.reason.<name>`), joined by a comma; one without a text stays as it is.
 */
export function reasonText(reason) {
  return reason
    .split(", ")
    .map((part) => (hasText(`ui.reason.${part}`) ? t(`ui.reason.${part}`) : part))
    .join(", ");
}

/**
 * Pick the text of the language of the interface from a value given per language (`{pt, en}`).
 * @param {*} value - a value of the params of an error.
 * @returns {*} the text in the language of the interface (else in English), or the value as it is.
 */
export function inLanguage(value) {
  return value !== null && typeof value === "object" && "en" in value ? (value[currentLanguage()] ?? value.en) : value;
}

/**
 * Put the params of an error in words: the values given per language, and the reason.
 * @param {Object} params - the params of an error.
 * @returns {Object} the same params with each value per language in the language of the interface, and `reason`
 *   translated when it has a text (`ui.reason.<name>`).
 */
function withReasonText(params) {
  const shown = Object.fromEntries(Object.entries(params ?? {}).map(([name, value]) => [name, inLanguage(value)]));
  if (typeof shown.reason !== "string") {
    return shown;
  }
  return { ...shown, reason: reasonText(shown.reason) };
}

/**
 * Turn an error answer into the text to show.
 * @param {ApiError} error - the error.
 * @returns {string} the translated text.
 */
export function errorText(error) {
  const key = `error.${error.code}`;
  return hasText(key) ? t(key, withReasonText(error.params)) : error.message;
}

/**
 * Run a call and show a refusal of the API in a toast.
 * @param {Function} call - the call to run.
 * @returns {Promise<Object|null>} the answer, or null after a refusal (already shown); other errors are thrown.
 */
export async function attempt(call) {
  try {
    return await call();
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
    return null;
  }
}

/** Codes of an error that trying again cannot fix: the project, the class or the image is gone. */
const GONE_CODES = ["project_not_found", "class_not_found", "image_not_found"];

/**
 * Tell whether repeating the request could work.
 * @param {ApiError} error - the error.
 * @returns {boolean} false when the thing the request names does not exist any more.
 */
export function canRetry(error) {
  return !GONE_CODES.includes(error?.code);
}

/**
 * Translate an error code that did not come from a request (for example the reason a file was refused).
 * @param {string} code - the stable code, for example "corrupted_image".
 * @param {Object} [params] - the values the text of the code needs.
 * @returns {string} the translated text of `error.<code>`, or the generic "unexpected error" text with the code.
 */
export function codeText(code, params = {}) {
  const key = `error.${code}`;
  return hasText(key) ? t(key, withReasonText(params)) : t("error.unknown", { code });
}

/** The reads (GET) on their way, by language and address: `{users, promise}`. */
const reading = new Map();

/** How long after a screen starts to load the answer of a project read is kept for the parts asking again. */
const SETTLE_MS = 1000;

/** The addresses kept for `SETTLE_MS`: the project, its types, tasks, label summary and the catalogue. */
const SETTLED_PATHS = [
  /^\/api\/projects\/[^/?]+(\/types|\/tasks(\/\d+\/jobs)?|\/search\/text\/options)?(\?|$)/,
  /^\/api\/projects\/[^/]+\/types\/[^/]+\/labels\/summary(\?|$)/,
  /^\/api\/jobs\?project=[^&]+$/,
  /^\/api\/families(\?|$)/,
];

/**
 * How long after it arrives the label summary is kept: a refresh asks for it from several parts (the counts, the goal
 * line, the Learn panel) that start at different times.
 */
const RECENT_MS = 2000;

/** The addresses kept for `RECENT_MS` after they arrive, also after the load of the screen: the label summary. */
const RECENT_PATHS = [/^\/api\/projects\/[^/]+\/types\/[^/]+\/labels\/summary(\?|$)/];

/** The address of one job, and the states in which it is over. */
const JOB_PATH = /^\/api\/jobs\/[^/?]+$/;
const ENDED = ["done", "failed", "cancelled"];

/**
 * The answers kept by language and address while a screen loads, and those of `RECENT_PATHS` for a moment after
 * they arrive, `{status, ok, consent, data, until}`: a write, an ended job or a change of the queue empties it.
 */
const settled = new Map();
/** The time the load of the screen ends: reads later than that are never kept nor answered from `settled`. */
let loadEnds = 0;
/** Counts the times `settled` was emptied, so a read that began before cannot be kept after it. */
let emptied = 0;
/** Counts the writes and the jobs that ended (not the loads of a screen): what `wroteSince` compares. */
let changes = 0;
/** The writes (not GET) on their way. */
let writing = 0;
/** True once `cl:queue` (a job started, moved on or ended) empties the answers kept. */
let listening = false;

/**
 * Tell whether the answer of an address is kept while a screen loads.
 * @param {string} path - the address.
 * @returns {boolean} true for the project, its types, tasks, label summary, jobs and the catalogue.
 */
function settles(path) {
  return SETTLED_PATHS.some((pattern) => pattern.test(path));
}

/**
 * Tell how long the answer of an address read now may be given again without asking the server.
 * @param {string} path - the address.
 * @returns {number} the time it stops being given (0: it is not kept).
 */
function keptUntil(path) {
  const recent = RECENT_PATHS.some((pattern) => pattern.test(path)) ? Date.now() + RECENT_MS : 0;
  const loading = Date.now() < loadEnds && settles(path) ? loadEnds : 0;
  return Math.max(recent, loading);
}

/** Forget the answers kept: something they describe may have changed. */
function forgetSettled() {
  settled.clear();
  emptied += 1;
}

/** Count a write or a job that ended, and forget the answers kept. */
function changed() {
  changes += 1;
  forgetSettled();
}

/**
 * Tell that a screen starts to load: for a second, the project, its types, tasks, label summary and jobs that
 * the parts of the screen read are read once, and a write or a job that ended drops them at once.
 */
export function beginLoad() {
  forgetSettled();
  loadEnds = Date.now() + SETTLE_MS;
}

/**
 * Send one request and read its answer.
 * @param {string} path - the address.
 * @param {string} method - the HTTP method.
 * @param {Object<string, string>} headers - the headers.
 * @param {*} body - the JSON to send, or undefined.
 * @returns {Promise<{status: number, ok: boolean, consent: boolean, data: *}>} the answer.
 * @throws {TypeError} when the server could not be reached.
 */
async function send(path, method, headers, body) {
  if (method === "GET") {
    return answerOf(await fetch(path, { method, headers }));
  }
  changed(); // what was read may change with this call
  writing += 1;
  try {
    return answerOf(await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) }));
  } finally {
    writing -= 1;
    changed(); // a read that began before the call ended must not be kept either
  }
}

/**
 * Read the answer of a request.
 * @param {Response} response - the response.
 * @returns {Promise<{status: number, ok: boolean, consent: boolean, data: *}>} the answer.
 */
async function answerOf(response) {
  const consent = response.headers.get("X-Consent-Needed") !== null;
  const data = response.status === 204 ? null : await response.json().catch(() => ({}));
  return { status: response.status, ok: response.ok, consent, data };
}

/**
 * Mark the writes made and the jobs that ended so far, to tell later whether one came since (`wroteSince`); the
 * load of a screen (`beginLoad`) is not one.
 * @returns {number|null} the mark; null while a write is on its way (what it changes may not be read yet).
 */
export function writeMark() {
  return writing > 0 ? null : changes;
}

/**
 * Tell whether a write was made, or was on its way, since a mark (a job that ended counts as one).
 * @param {number|null} mark - what `writeMark` gave.
 * @returns {boolean} true when what was read since the mark may already be out of date.
 */
export function wroteSince(mark) {
  return mark === null || writing > 0 || changes !== mark;
}

/**
 * Read an address, sharing the request with whoever asks for the same address while it is on its way (one screen
 * asks for the same thing from several parts at once).
 * @param {string} path - the address.
 * @param {Object<string, string>} headers - the headers.
 * @returns {Promise<{status: number, ok: boolean, consent: boolean, data: *}>} the answer; when the read was shared,
 *   each caller gets its own copy of the data, so none changes what another one holds.
 */
async function sharedRead(path, headers) {
  const key = `${headers["Accept-Language"]} ${path.replace(/\?$/, "")}`;  // "x?" and "x" are one address
  if (!listening && typeof document !== "undefined") {  // no page (a test under Node): nothing to hear
    listening = true;
    document.addEventListener("cl:queue", () => forgetSettled());  // what the kept answers describe may have changed
  }
  const kept = settled.get(key);
  if (kept && Date.now() < kept.until) {
    const { until, ...answer } = kept;
    return { ...answer, data: structuredClone(answer.data) };
  }
  const begun = emptied;
  let call = reading.get(key);
  if (!call) {
    call = { users: 0, promise: send(path, "GET", headers, undefined).finally(() => reading.delete(key)) };
    reading.set(key, call);
  }
  call.users += 1;
  const answer = await call.promise;
  if (JOB_PATH.test(path) && ENDED.includes(answer.data?.state)) {
    changed(); // a job that ended changed what it worked on
  } else if (begun === emptied && answer.ok && !answer.consent && keptUntil(path) > Date.now()) {
    settled.set(key, { ...answer, data: structuredClone(answer.data), until: keptUntil(path) });
  }
  return call.users > 1 ? { ...answer, data: structuredClone(answer.data) } : answer;
}

/**
 * Call the API. Reads of the same address at the same time make one request (see `sharedRead`).
 * @param {string} path - the address, for example "/api/projects".
 * @param {Object} [options] - how to call it.
 * @param {string} [options.method="GET"] - the HTTP method.
 * @param {*} [options.body] - sent as JSON when given.
 * @param {boolean} [options.quiet=false] - do not show a toast on error (the caller shows its own message).
 * @returns {Promise<*>} the JSON answer, or null for "no content".
 * @throws {ApiError} when the server answers with an error or cannot be reached.
 */
export async function api(path, { method = "GET", body, quiet = false } = {}) {
  // "Consent needed" is a question, not a failure: with this header the server answers it with 200 (and
  // `X-Consent-Needed`), because a browser writes every 4xx answer to the console as an error.
  const headers = { Accept: "application/json", "Accept-Language": currentLanguage(), "X-Consent-Probe": "1" };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  let answer;
  try {
    if (method === "GET" && body === undefined) {
      answer = await sharedRead(path, headers);
    } else {
      answer = await send(path, method, headers, body);
    }
  } catch (cause) {
    const error = new ApiError(0, "network", {}, t("ui.error.network"));
    if (!quiet) {
      showToast(t("ui.error.network"), { kind: "error" });
    }
    throw error;
  }
  if (answer.status === 204) {
    return null;
  }
  const { data } = answer;
  if (answer.ok && !answer.consent) {
    return data;
  }
  const error = new ApiError(answer.consent ? 409 : answer.status, data.code ?? "unknown", data.params ?? { code: String(answer.status) }, data.detail ?? "");
  if (!quiet) {
    showToast(errorText(error), { kind: "error" });
  }
  throw error;
}

/**
 * Show the error of a request that was not shown yet (it was sent with `quiet`) as a toast.
 * @param {Error} error - what was thrown.
 * @throws {Error} the same error when it is not an `ApiError`: it is a bug, not an answer of the server.
 */
export function report(error) {
  if (!(error instanceof ApiError)) {
    throw error;
  }
  showToast(errorText(error), { kind: "error" });
}

/**
 * Let a request fail without a word: for a help the screen can do without.
 * @param {Promise<*>} promise - the request.
 * @returns {Promise<*>} resolves with the answer, or with `undefined` when it failed.
 */
export function quietly(promise) {
  return promise.catch(() => undefined);
}
