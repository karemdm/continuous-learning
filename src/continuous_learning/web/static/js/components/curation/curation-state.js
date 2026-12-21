/**
 * The state of the Curation tab and the pure parts of it: the checks, how each one is counted in a scope and the
 * thresholds of the health filters.
 * @module components/curation/curation-state
 */

export const CHECKS = ["leaks", "duplicates", "similar", "mislabels", "unusable", "odd", "exposure", "blurry", "picks", "excluded"];
export const ICONS = { leaks: "warning", duplicates: "copy", similar: "layers", mislabels: "tag", unusable: "close", odd: "fit", exposure: "theme", blurry: "eye", picks: "sparkle", excluded: "minus" };
export const TONES = { leaks: "danger", duplicates: "warn", similar: "info", mislabels: "danger", unusable: "danger", odd: "warn", exposure: "warn", blurry: "warn", picks: "info", excluded: "neutral" };
export const HEALTH_ISSUES = {
  unusable: ["unreadable", "missing", "changed"],
  odd: ["tiny", "odd_shape", "uniform"],
  exposure: ["dark", "bright"],
  blurry: ["blurry"],
};
export const LIMIT_ISSUES = { min_side: "tiny", max_aspect: "odd_shape", min_contrast: "uniform", dark: "dark", bright: "bright", min_sharpness: "blurry" };  // the issue each threshold finds
export const DEFAULT_LIMITS = { min_side: 64, max_aspect: 4, min_contrast: 0.02, dark: 0.08, bright: 0.92, min_sharpness: 25 };
export const SELECTION_GRID_MAX = 500;  // the image list takes this many ids at once

/** Do nothing: the hook a caller leaves out. */
function ignore() {}

/**
 * Give the place in the list of the excluded images and its ticks for a new list (a new scope).
 * @returns {{offset: number, chosen: Set<string>, every: boolean}} the first page, nothing ticked.
 */
export function freshExcluded() {
  return { offset: 0, chosen: new Set(), every: false };
}

/**
 * Make the state of the tab.
 * @param {Object} options - what the tab works on.
 * @param {{id: string, type: string}} options.project - the project and its annotation type.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - its classes.
 * @param {Function} options.getTasks - gives the tasks of the project (`{id, name}`).
 * @param {Function} options.getTotal - gives how many images the project has.
 * @param {Function} [options.onChanged] - called after an action of the tab changed images.
 * @param {AbortSignal} options.signal - aborting it stops the loading.
 * @returns {Object} the state.
 */
export function createState({ project, classes, getTasks, getTotal, onChanged = ignore, signal }) {
  return {
    project,
    classes,
    getTasks,
    getTotal,
    onChanged,
    signal,
    visible: false,
    loaded: false,
    check: "leaks",
    task: null,
    parts: { findings: null, labelCheck: null, health: null, excluded: null },
    excludedView: freshExcluded(),
    limits: { ...DEFAULT_LIMITS },
    picks: null,
    ids: [],
    outOfScope: 0,
    source: "",
    findingCache: null,
    summary: null,
    gallery: null,
    generation: 0,
    embedding: null,  // the run of the embed job while it runs: every block drawn meanwhile joins it
    embedProgress: null,
  };
}

/**
 * Tell whether a row of a finding belongs to the scope.
 * @param {{task: number|null}} row - an image row with its task.
 * @param {number|null} task - the task of the scope, or null for all.
 * @returns {boolean} true when it is in scope.
 */
export function inScope(row, task) {
  return task === null || row.task === task;
}

/**
 * Keep the groups that have an image in the scope.
 * @param {Array<{images: Array<{task: number|null}>}>} groups - duplicate, similar or leak groups.
 * @param {number|null} task - the scope.
 * @returns {Array<Object>} the groups with at least one image in scope.
 */
export function groupsInScope(groups, task) {
  return groups.filter((group) => group.images.some((row) => inScope(row, task)));
}

/**
 * Collect the health findings of some issues, each image once, in the scope.
 * @param {Object|null} health - the answer of `curation/health`.
 * @param {string[]} issues - the issues of one tile.
 * @param {number|null} task - the scope.
 * @returns {Array<Object>} the images with their measures.
 */
export function healthRows(health, issues, task) {
  const seen = new Map();
  for (const issue of issues) {
    for (const row of health?.findings?.[issue] ?? []) {
      if (inScope(row, task) && !seen.has(row.id)) {
        seen.set(row.id, { ...row, issue });
      }
    }
  }
  return [...seen.values()];
}

/**
 * Count what each tile shows, in the scope. A part the server could not read, or a check that has not run yet (the
 * groups before the images are embedded), gives null.
 * @param {Object} s - the state.
 * @returns {Object<string, number|null>} the count of each check.
 */
export function countChecks(s) {
  const { findings, labelCheck, health, excluded } = s.parts;
  const { task } = s;
  const counts = {
    leaks: findings?.ready ? groupsInScope(findings.leaks, task).length : null,
    duplicates: findings?.ready ? groupsInScope(findings.duplicates, task).length : null,
    similar: findings?.ready && findings.similar_ready ? groupsInScope(findings.similar, task).length : null,
    mislabels: labelCheck?.ready ? labelCheck.suspects.filter((row) => inScope(row, task)).length : null,
    picks: s.picks === null ? null : s.picks.picks.length,
    excluded: excluded === null ? null : excluded.total,  // read for the scope by the server
  };
  for (const tile of Object.keys(HEALTH_ISSUES)) {
    counts[tile] = health?.ready ? (health.tiles?.[tile] ?? 0) : null;  // counted by the server in the scope
  }
  return counts;
}
