/**
 * The calls of the box Label screen to the server and the review data it keeps: the summary of the scope, the review segments and their filter, the newer version, the cutoffs of the threshold, new classes and the click-to-segment service.
 * @module components/boxes/box-data
 */

import { api } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { ALL, withClassIds } from "../../shell/image-filter.js";
import { writeSetting } from "../../shell/store.js";
import { showToast } from "../../shell/toast.js";
import { openBoxBatch } from "../box-batch.js";
import { readProjectSummary, readScopeSummary } from "../label-scope.js";
import { askConsent } from "../learn-panel.js";
import { scopeQuery } from "../scope-bar.js";
import { chooseClass } from "./box-nav.js";
import { paintThreshold } from "./box-paint.js";
import { SUMMARY_DELAY_MS } from "./box-state.js";

/** The name the consent of the weights gives to each click-to-segment network (SAM 2.1 when the component is not here). */
const SAM_NAMES = { mobilesam: "MobileSAM", samhq: "SAM-HQ" };

/**
 * Show a sentence and a link instead of the screen.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} textKey - the text.
 * @param {string} linkKey - the text of the link.
 * @param {string} href - where the link goes.
 */
export function showEmpty(s, textKey, linkKey, href) {
  s.q("#label-empty-text").textContent = t(textKey);
  s.q("#label-empty-link").textContent = t(linkKey);
  s.q("#label-empty-link").setAttribute("href", href);
  s.q("#label-empty").hidden = false;
}

/**
 * Read the numbers of the scope (job or task) or of the whole project.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Promise<Object>} the summary.
 */
export function readSummary(s) {
  return s.scope ? readScopeSummary(s.project.id, s.project.type, s.scope) : readProjectSummary(s.base);
}

/**
 * Read the three buckets of the scope (to label, to review, labeled), the states and the suggestions per level.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Promise<Object|null>} the `suggestions` block of the summary, or null when it could not be read.
 */
export async function readReview(s) {
  const query = new URLSearchParams(s.scope ? scopeQuery(s.scope) : {});
  for (const id of s.classIds) {
    query.append("class_id", id);
  }
  if (s.includeHeld) {
    query.set("include_reference", "true");
  }
  try {
    const out = await api(`${s.base}/labels/summary?${query}`, { quiet: true });
    return { ...out.suggestions, status: out.status };
  } catch (error) {
    return null;
  }
}

/**
 * Build the filter of a segment of the review (the segments add up to every image of the scope).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {"to_label"|"review"|"labeled"} segment - the segment.
 * @param {string|null} [level] - the level of "Suggestions to review", or null for all.
 * @param {string|null} [status] - under "Labeled": one state of the images, or null for all.
 * @returns {Object} the filter of the queue.
 */
export function segmentFilter(s, segment, level = null, status = null) {
  if (segment === "labeled" && status) {
    return { kind: "status", classIds: s.classIds, status: [status], includeReference: s.includeHeld };
  }
  return { kind: segment, classIds: s.classIds, level, includeReference: s.includeHeld, order: s.order };
}

/**
 * Show the images of a segment of the review (the person changed the segment, the level, the state or the toggle).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{segment: string|null, level: string|null, status: string|null, includeReference: boolean}} state - the
 *   review filter.
 */
export function applyReview(s, state) {
  const held = state.includeReference !== s.includeHeld;
  s.includeHeld = state.includeReference;
  if (state.order !== s.order) {
    s.order = state.order;
    writeSetting(s.orderKey, s.order);
  }
  s.filter = state.segment === null ? withClassIds(ALL, s.classIds) : segmentFilter(s, state.segment, state.level, state.status);
  if (state.segment !== null) {
    writeSetting(s.segmentKey, state.segment);  // "Show everything" is not a tab: the last tab stays remembered
  }
  s.filters.set(s.filter);
  s.queue.reload(s.filter);
  if (held) {
    refreshSummary(s);
  }
}

/**
 * Read the summary again and redraw the progress and the counts of the classes (later while a change waits to
 * be saved, since the server does not know it yet).
 * @param {Object} s - the state of the screen (`createState`).
 */
export async function refreshSummary(s) {
  if (s.session.pending()) {
    s.summaryTimer = window.setTimeout(() => refreshSummary(s), SUMMARY_DELAY_MS);
    return;
  }
  try {
    s.summary = await readSummary(s);
    s.progress.update(s.summary);
    s.picker.setCounts(s.summary.per_class);
    s.counts = (await readReview(s)) ?? s.counts;
    s.reviewFilter.setCounts(s.counts, s.loadedModel);
    checkVersion(s);
    readSteps(s);
    s.learn.refresh();
  } catch (error) {
    /* the numbers on screen stay */
  }
}

/**
 * Compare the version the suggestions come from now with the one on screen. The first version just fills the list
 * (nothing was under the hands of the person); a newer one changes the line of the model to "Updated by mN" with
 * Show, and the list, the open image and the focus stay as they are until the person presses it.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function checkVersion(s) {
  const latest = s.counts?.model ?? null;
  if (latest === null) {
    return;
  }
  if (s.loadedModel === null) {
    s.loadedModel = latest;
    s.errorLayer.setModel(s.loadedModel);
    s.reviewFilter.setCounts(s.counts, s.loadedModel);
    if (s.filter.kind === "review" && s.queue.state().total === 0) {
      s.queue.reload(s.filter);  // the "Learn first" empty state is replaced in place by the list
    }
    return;
  }
  s.reviewFilter.setNewer(latest === s.loadedModel ? null : latest);
}

/**
 * Show the suggestions of a newer version (Show, Shift+N): the list and the counts are read again for the same
 * filter and the open image is selected again at the same place; its suggested boxes are drawn again. A label
 * already stored is never touched.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {number} model - the version to show.
 * @returns {Promise<void>} resolves when the list is in; rejects when it could not be read (the line stays).
 */
export async function showNewer(s, model) {
  const image = s.queue.current();
  const keep = image ? { id: image.id, index: s.queue.index() } : { id: "", index: 0 };
  s.review.forgetAll();
  if (!(await s.queue.reload(s.filter, keep))) {
    throw new Error("not loaded");
  }
  s.loadedModel = model;
  s.errorLayer.setModel(s.loadedModel);
  s.counts = (await readReview(s)) ?? s.counts;
  s.reviewFilter.setCounts(s.counts, s.loadedModel);
  checkVersion(s);
  readSteps(s);
}

/**
 * Read the cutoffs of the threshold slider (placed by rank of the scores of the suggestions of the scope), and for
 * masks and regions whether the version that suggested gives real scores (without them the slider stays out).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Promise<void>} resolves when the slider has them (it keeps its steps when they cannot be read).
 */
export async function readSteps(s) {
  if ((s.counts?.to_review ?? 0) === 0 && s.threshold.value() === 0) {
    s.threshold.setBatch(0);
    return;
  }
  try {
    const query = new URLSearchParams(s.scope ? scopeQuery(s.scope) : {});
    const out = await api(`${s.base}/suggestions/summary?${query}`, { quiet: true });
    s.likelyInScope = { boxes: out.boxes.likely ?? 0, images: out.images.likely ?? 0 };
    s.scopeScored = out.provides_scores === true;
    s.threshold.setBatch(s.likelyInScope.boxes, out.likely ?? null);
    if (!s.shaped || s.scopeScored) {
      s.threshold.setSteps(out.thresholds);
    }
    s.review.setThreshold(s.threshold.value());
    s.review.setLevels(s.threshold.levels());
    paintThreshold(s);
  } catch (error) {
    /* the slider keeps the steps it has */
  }
}

/**
 * Open the dialog that accepts the Likely boxes (or masks and regions) of the scope as they are, after a sample was
 * checked.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function openBatch(s) {
  openBoxBatch({
    base: s.base,
    scope: s.scope,
    shaped: s.shaped,
    likely: s.likelyInScope,
    className: (id) => s.byId.get(id)?.name ?? id,
    onDone: () => window.location.reload(),  // the labels changed under every cached image: start from what is stored
  });
}

/**
 * Make a class from a name typed in the picker and make it the current one.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} name - the name typed.
 * @returns {Promise<void>} resolves when the class exists; rejects with the refusal of the API.
 */
export async function createClass(s, name) {
  const made = await api(`${s.base}/classes`, { method: "POST", body: { name }, quiet: true });
  s.classes.push(made);
  s.byId.set(made.id, made);
  s.picker.setClasses([...s.classes]);
  s.queue.setClasses(s.classes);
  s.filters.setClasses(s.classes);
  s.progress.setClasses(s.classes);
  showToast(t("ui.label.class_created", { name: made.name }), { kind: "ok" });
  chooseClass(s, made);
}

/**
 * Change the review filter from the screen itself (a button of the empty state) as if the person had.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} next - the parts of the review filter to change (`segment`, `level`, `status`, `includeReference`).
 */
export function chooseReview(s, next) {
  const state = { segment: s.filter.kind === "status" ? "labeled" : s.filter.kind, level: s.filter.level ?? null, status: null, includeReference: s.includeHeld, order: s.order, ...next };
  s.reviewFilter.set(state);
  applyReview(s, state);
}

/**
 * Take the classes out of the filter ("Show all classes" of an empty list); the segment stays.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function showAllClasses(s) {
  s.classIds = [];
  s.filter = withClassIds(s.filter, []);
  s.filters.set(s.filter);
  s.queue.reload(s.filter);
  refreshSummary(s);
}

/**
 * The calls of click-to-segment to the server (issue #227): prepare the images, decode the prompts, follow and
 * cancel the encoder, ask the consent to download the weights and stop the warm worker when the view closes.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object} the service `shapes/mask-sam.js` takes.
 */
export function segmentService(s) {
  const path = `/api/projects/${encodeURIComponent(s.project.id)}/ml/sam`;
  return {
    prepare: (imageIds, consent, component) => api(`${path}/prepare`, { method: "POST", body: { image_ids: imageIds, consent, component }, quiet: true }),
    engines: () => api("/api/ml/sam/engines", { quiet: true }),
    decode: (body) => api(`${path}/decode`, { method: "POST", body, quiet: true }),
    outline: (body) => api(`${path}/outline`, { method: "POST", body, quiet: true }),
    job: (id) => api(`/api/jobs/${encodeURIComponent(id)}`, { quiet: true }),
    cancel: (id) => api(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST", quiet: true }),
    consent: (error) => askConsent(error.params, "ui.sam.consent_accept", `${SAM_NAMES[error.params?.component] ?? "SAM 2.1"} ${error.params?.variant ?? ""}`.trim()),
    close: () => navigator.sendBeacon?.("/api/ml/sam/close"),
  };
}

/**
 * Give the address of the PNG of a painted mask of an image.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 * @param {string} id - the mask.
 * @returns {string} the address.
 */
export function maskUrl(s, imageId, id) {
  return `${s.base}/labels/${encodeURIComponent(imageId)}/masks/${encodeURIComponent(id)}.png`;
}
