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
const DEFAULT_LIMITS = { min_side: 64, max_aspect: 4, min_contrast: 0.02, dark: 0.08, bright: 0.92, min_sharpness: 25 };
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
    checkPicked: false,  // the person pressed a tile (or came back to a check): the tiles no longer choose it
    task: null,
    parts: { findings: null, labelCheck: null, health: null, excluded: null },
    excludedView: freshExcluded(),
    healthList: null,  // the rows of the open health tile read so far (`tile`, `health`, `rows`, `total`)
    healthQueued: false,  // the health check was queued by itself once for images it never measured
    limits: { ...DEFAULT_LIMITS },
    picks: null,
    ids: [],
    outOfScope: 0,
    source: "",
    findingCache: null,
    flagged: {},  // the health tiles of the images the grid can show (`refreshFlags`)
    groupFlags: {},  // the leaks and duplicates of the images the grid can show (`refreshFlags`)
    checkFlags: {},  // the class the label check suggests for the images the grid can show (`refreshFlags`)
    mislabelList: null,  // the suspects read so far (`labelCheck`, `rows`, `total`)
    checkRun: null,  // the follow of the label check job that runs (`job`, `done`)
    groupList: null,  // the groups of the open check read so far (`check`, `findings`, `groups`, `total`)
    keptChoice: new Map(),  // the image chosen to stay, by group of copies (none: the suggested one stays)
    summary: null,
    gallery: null,
    generation: 0,
    embedding: null,  // the run of the embed job while it runs: every block drawn meanwhile joins it
    embedProgress: null,
  };
}

/**
 * Count what each tile shows, in the scope. A part the server could not read, or a check that has not run yet (the
 * groups before the images are embedded, or a scope none of whose images is embedded), gives null.
 * @param {Object} s - the state.
 * @returns {Object<string, number|null>} the count of each check.
 */
export function countChecks(s) {
  const { findings, labelCheck, health, excluded } = s.parts;
  const map = s.map?.m.data;
  const embedded = !(map?.ready && map.count === 0);  // the checks of the images read their embeddings
  const counts = {
    leaks: embedded && findings?.ready ? findings.counts.leaks : null,  // counted by the server in the scope
    duplicates: embedded && findings?.ready ? findings.counts.duplicates : null,
    similar: embedded && findings?.ready && findings.similar_ready ? findings.counts.similar : null,
    mislabels: embedded && labelCheck?.ready ? labelCheck.count : null,  // counted by the server in the scope
    picks: s.picks === null || !embedded ? null : s.picks.picks.length,
    excluded: excluded === null ? null : excluded.total,  // read for the scope by the server
  };
  for (const tile of Object.keys(HEALTH_ISSUES)) {
    counts[tile] = health?.ready ? (health.tiles?.[tile] ?? 0) : null;  // counted by the server in the scope
  }
  return counts;
}
