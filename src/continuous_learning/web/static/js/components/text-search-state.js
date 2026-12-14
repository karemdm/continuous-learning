/**
 * The pure parts of the image search by text: the backbone to start with, the name of each backbone and the line
 * that says where a search stands (waiting in the queue, computing the embeddings, no image, refused...). Nothing
 * here touches the page, so the screens and the tests share it.
 * @module components/text-search-state
 */

/** How many images a search gives, best first (the ids filter of Data takes up to 500). */
export const RESULT_LIMIT = 100;

/** The longest text of a search (the server refuses more with 422). */
export const QUERY_MAX = 200;

/** The line of each step of the job (`progress.phase`); a step it does not name reads as the embeddings. */
const STEP_KEYS = { download: "ui.text_search.step_download", embed: "ui.text_search.step_embed", encode_text: "ui.text_search.step_encode" };

/** The key of the browser setting that keeps the backbone chosen, per project. */
export const BACKBONE_KEY = "text_search_backbone";

/**
 * Choose the backbone a screen starts with: the one kept for the project when it is still offered, else the
 * default of the server (the one with the most images embedded), else the first.
 * @param {Array<{component: string}>} options - the backbones of `GET .../search/text/options`.
 * @param {string|null} saved - the component kept in the browser, or null.
 * @param {string|null} fallback - the `default` of the server.
 * @returns {string|null} the component, or null when none is offered.
 */
export function pickBackbone(options, saved, fallback) {
  const offered = options.map((option) => option.component);
  if (saved && offered.includes(saved)) {
    return saved;
  }
  if (fallback && offered.includes(fallback)) {
    return fallback;
  }
  return offered[0] ?? null;
}

/**
 * Give the name of a backbone in the language of the screen.
 * @param {{component: string, name?: Object<string, string>}} option - a backbone of the options.
 * @param {string} lang - `pt` or `en`.
 * @returns {string} its name, else the English one, else the component id.
 */
export function backboneName(option, lang) {
  return option.name?.[lang] || option.name?.en || option.component;
}

/**
 * Tell what the first search with a backbone does before it can rank the images.
 * @param {{images: number, embedded: number, download_bytes: number}|null} option - the backbone chosen.
 * @returns {{key: string, values: Object}|null} the hint, or null when it is ready (or there is no image).
 */
export function preparationHint(option) {
  if (!option || option.images === 0) {
    return null;
  }
  const missing = option.images - option.embedded;
  if (option.download_bytes > 0) {
    return { key: "ui.text_search.hint_download", values: { count: option.images } };
  }
  return missing > 0 ? { key: "ui.text_search.hint_embed", values: { count: missing } } : null;
}

/**
 * Give the line of a job that prepares the search: waiting behind another job, or its step and how far.
 * @param {{state: string, progress?: {done: number, total: number, unit?: string, phase?: string|null}}} job - the job.
 * @returns {{key: string, values: Object, busy: boolean, done: number, total: number}} the text key and its values,
 *   and the bar (`total` 0 when the step does not say how far).
 */
export function jobLine(job) {
  const progress = job.progress ?? { done: 0, total: 0 };
  if (job.state === "queued") {
    return { key: "ui.text_search.queued", values: {}, busy: true, done: 0, total: 0 };
  }
  const step = STEP_KEYS[progress.phase] ?? STEP_KEYS.embed;
  const counted = step === STEP_KEYS.embed && progress.unit !== "bytes" && progress.total > 0;  // images: "40 of 200"
  const key = counted ? "ui.text_search.step_embed_count" : step;
  return { key, values: { done: progress.done, total: progress.total }, busy: true, done: progress.done, total: progress.total };
}

/**
 * Give the line of an answer of the search that ranked nothing.
 * @param {{ready: boolean, reason: string|null}} answer - the answer of `.../search/text`.
 * @returns {{key: string, values: Object}|null} the line, or null when it ranked the images.
 */
export function answerLine(answer) {
  if (answer.ready) {
    return null;
  }
  return answer.reason === "no_images" ? { key: "ui.text_search.no_images", values: {} } : { key: "ui.text_search.not_ready", values: {} };
}

/**
 * Give the line of a job that ended without a ranking.
 * @param {{state: string}|null} job - the job as it ended, or null when it did not end in the time allowed.
 * @returns {{key: string, values: Object}|null} the line, or null when it ended well.
 */
export function endLine(job) {
  if (job === null) {
    return { key: "ui.text_search.still_running", values: {} };
  }
  if (job.state === "cancelled") {
    return { key: "ui.text_search.cancelled", values: {} };
  }
  return job.state === "failed" ? { key: "ui.text_search.failed", values: {} } : null;
}
