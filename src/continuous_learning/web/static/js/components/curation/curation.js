/**
 * The Curation and Map tabs of Data, one part that shows either. Curation: findings about the images (leaks,
 * duplicates, possible mislabels, health), diverse picks and the excluded images, each a tile that opens its panel.
 * Map: the map of the similarity with its side column and the search by text (its results become the selection).
 * Both have a scope (all tasks or one) and share one selection, with the actions on it and the grid of the selected
 * images under the panel of the check or under the map. The map and the search come in their own modules.
 * Everything is a finding for a person to act on: nothing here changes an image by itself.
 * @module components/curation/curation
 */

import { ApiError } from "../../shell/api.js";
import { Debounce } from "../../shell/debounce.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { createOutlines } from "../grid/grid-outlines.js";
import { createImageGrid } from "../image-grid.js";
import { createActionBar, excludeNow, restoreNow, trashNow } from "./curation-actions.js";
import { createMapSection } from "./curation-map.js";
import { createRegionsPanel } from "./curation-regions.js";
import { readRegions } from "./map-api.js";
import { moveHandle } from "./regions-edit.js";
import { readCuration, readPicks, refreshPicks, savePickCount } from "./curation-api.js";
import { joinEmbed } from "./curation-embed.js";
import { attachHealth, measureNew, runHealth } from "./curation-health.js";
import { decorateFinding, emptySelection, gridLineText, redecorateFindings } from "./curation-findings-view.js";
import { drawGroups, moreGroups, reloadFindings } from "./curation-groups.js";
import { drawExcluded, readExcluded, reloadExcluded, turnExcluded } from "./curation-excluded.js";
import { drawHealth, drawMislabels, drawPicks, followCheck, moreHealth, moreMislabels, reloadHealth, reloadMislabels } from "./curation-lists.js";
import { createState, freshExcluded, HEALTH_ISSUES } from "./curation-state.js";
import { actionIds, refreshSelection } from "./curation-selection.js";
import { checkHelp, checkLabel, checkMore } from "./curation-text.js";
import { drawTiles } from "./curation-tiles.js";
import { openGallery } from "./curation-gallery.js";
import { takeCurationPlace } from "./curation-return.js";
import { viewImage } from "./curation-viewer.js";
import { saveSelection } from "./regions-actions.js";
import { createCurationSearch, leaveSearch } from "./curation-search.js";

const LIMIT_DEBOUNCE_MS = 350;
/** The two ways the part shows: the checks (the Curation tab) and the map (the Map tab). */
const CHECKS_MODE = "checks";
const MAP_MODE = "map";
/** The parts of the selection line, by role, in their order. */
const SELECTED_PARTS = { taught: "ui.curation.selected_part.taught", measure: "ui.curation.selected_part.measure", in_progress: "ui.curation.selected_part.in_progress", unlabeled: "ui.curation.selected_part.unlabeled" };

/**
 * Create the tab.
 * @param {Object} options - what the tab works on.
 * @param {{id: string, type: string}} options.project - the project and its annotation type.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - its classes.
 * @param {Function} options.getTasks - gives the tasks of the project (`{id, name}`).
 * @param {Function} options.getTotal - gives how many images the project has (the share of each tile).
 * @param {Function} [options.onChanged] - called after an action of the tab changed images (a label, a role, a review,
 *   an exclusion), so the page around it reads its counts again.
 * @param {AbortSignal} options.signal - aborting it stops the loading.
 * @returns {{element: HTMLElement, show: Function, reload: Function, repaint: Function}} the tab: its element,
 *   `show(on, mode)` (shown or hidden, as the checks or the map; the first time it reads the findings), `reload()`
 *   and `repaint()` (texts again).
 */
export function createCuration(options) {
  const s = createState(options);
  buildParts(s);
  buildMap(s);
  s.grid = createImageGrid({ projectId: s.project.id, scope: { type: s.project.type }, classes: s.classes, signal: s.signal, onChange: () => paintBar(s), onOpen: (index) => viewImage(s, s.grid, index), clickOpens: true, decorate: (cell, image) => decorateTile(s, cell, image) });
  s.outlines = createOutlines({ projectId: s.project.id, type: s.project.type, classes: s.classes, grid: s.grid.element });  // follows Show labels of Data and the gallery
  s.gridHost.append(s.grid.element);
  s.bar = createActionBar(s, { ids: () => actionIds(s), grid: s.grid, reload: () => afterAction(s), clear: () => s.map.m.hooks.onPick([], false), view: () => openGroup(s, currentGroup(s)), saveRegion: () => saveSelection(s, () => reloadRegions(s)) });
  s.barHost.append(s.bar.element);
  s.search = createCurationSearch(s, (ids, source) => select(s, ids, source));
  s.head.append(s.search.element, s.search.status);
  arrange(s);
  return { element: s.element, show: (on, mode) => show(s, on, mode), reload: () => reload(s), repaint: () => paint(s) };
}

/**
 * Draw the marks of a finding and the outlines of the objects on a thumbnail of the grid under the map.
 * @param {Object} s - the state of the tab.
 * @param {HTMLElement} cell - the thumbnail.
 * @param {Object} image - its image.
 */
function decorateTile(s, cell, image) {
  decorateFinding(s, cell, image);
  s.outlines.decorate(cell, image);
}

/**
 * Build the empty parts of the tab.
 * @param {Object} s - the state of the tab.
 */
function buildParts(s) {
  s.scopeSelect = el("select", { id: "cur-scope", class: "input", "aria-label": t("ui.curation.scope") });
  s.scopeSelect.addEventListener("change", () => setScope(s));
  s.scopeLabel = el("label", { class: "cur-scope", for: "cur-scope" }, el("span", { text: t("ui.curation.scope") }), s.scopeSelect);
  s.tilesRow = el("div", { class: "cur-tiles", role: "group", "aria-label": t("ui.curation.checks") });
  s.panel = el("section", { class: "cur-panel", "aria-live": "polite" });
  s.summaryLine = el("p", { class: "cur-summary", role: "status" });
  s.barHost = el("div", { class: "cur-bar-host" });
  s.gridHost = el("div", { class: "cur-grid" });
  s.gridLine = el("p", { class: "cur-grid-line", hidden: true });
  s.mapRow = el("div", { class: "cur-maprow" });
  s.head = el("div", { class: "cur-head" }, s.scopeLabel);
  s.element = el("div", { class: "curation", hidden: true }, s.head, s.tilesRow, s.mapRow, s.panel, s.summaryLine, s.barHost, s.gridLine, s.gridHost);
  s.mode = CHECKS_MODE;
}

/**
 * Show the parts of the mode: the checks keep the tiles, the panel of the active check and the selection line under
 * it; the map keeps the search, the map and its side column, which takes the selection line. The action bar and the
 * grid of the selection follow on the full width in both.
 * @param {Object} s - the state of the tab.
 */
function arrange(s) {
  const map = s.mode === MAP_MODE;
  s.element.dataset.mode = s.mode;
  s.tilesRow.hidden = map;
  s.panel.hidden = map;
  s.mapRow.hidden = !map;
  if (map) {
    s.side.append(s.summaryLine);
  } else {
    s.panel.after(s.summaryLine);
  }
  repaintHead(s);
}

/**
 * Show the search only on the map once the images are embedded, and the head only when it holds something.
 * @param {Object} s - the state of the tab.
 */
function repaintHead(s) {
  const bare = s.map.m.data?.reason === "not_embedded";  // the map shows one empty state; nothing to search or draw yet
  s.search.element.hidden = bare || s.mode !== MAP_MODE;
  s.head.hidden = (bare && s.mode === MAP_MODE) || (s.scopeLabel.hidden && s.search.element.hidden);  // no scope for a map that does not exist
}

/**
 * Build the map and its side column (the cluster buttons and the Regions panel) and put them side by side.
 * @param {Object} s - the state of the tab.
 */
function buildMap(s) {
  s.regions = [];
  s.regionNext = 1;
  s.draftIds = [];
  s.map = createMapSection({
    project: s.project,
    classes: s.classes,
    signal: s.signal,
    getTask: () => s.task,
    getRegions: () => s.regions,
    onPick: (ids, additive) => pickFromMap(s, ids, additive),
    onDraft: (ids) => draftFromMap(s, ids),
    onEdit: (index, world) => editFromMap(s, index, world),
    onEmbed: (onProgress) => joinEmbed(s, onProgress, () => reload(s)),
    onClusters: () => paintSummary(s),
    onOpenGroup: (group) => openGroup(s, group),
  });
  s.regionsPanel = createRegionsPanel(s, { done: () => reloadRegions(s), show: (ids, source) => select(s, ids, source), open: (group) => openGroup(s, group), repaint: () => repaintMap(s) });
  s.side = el("div", { class: "cur-side" }, s.map.clusters, s.regionsPanel.element);
  s.mapRow.append(s.map.element, s.side);
}

/**
 * Give the group the selection is: the cluster picked, else the one region ticked, else none.
 * @param {Object} s - the state of the tab.
 * @returns {{kind: string, id: string|number}|null} the group.
 */
function currentGroup(s) {
  const m = s.map.m;
  if (m.focusCluster !== null) {
    return { kind: "cluster", id: m.focusCluster };
  }
  return m.chosenRegions.size === 1 ? { kind: "region", id: [...m.chosenRegions][0] } : null;
}

/**
 * Select a cluster or a region (only that one), as a pick on the map or a tick in the Regions panel does.
 * @param {Object} s - the state of the tab.
 * @param {{kind: string, id: string|number}} group - the cluster or region.
 * @returns {Promise<void>} resolves when the selection is read.
 */
async function selectGroup(s, group) {
  const m = s.map.m;
  m.draft = null;
  s.draftIds = [];
  m.chosenRegions.clear();
  if (group.kind === "cluster") {
    m.focusCluster = group.id;
    const ids = (m.data?.ids ?? []).filter((_, index) => m.data.cluster[index] === group.id);
    await select(s, ids, t("ui.curation.source.cluster", { id: group.id + 1 }));
    return;
  }
  m.focusCluster = null;
  const region = s.regions.find((item) => item.id === group.id);
  if (region) {
    m.chosenRegions.add(region.id);
  }
  await select(s, region ? region.ids : [], region ? region.name : "");
}

/**
 * Open the full-screen gallery on a group (selecting it first), or on the selection when there is no group.
 * @param {Object} s - the state of the tab.
 * @param {{kind: string, id: string|number}|null} group - the cluster or region, or null.
 * @returns {Promise<void>} resolves when the gallery is open (or nothing was there to show).
 */
async function openGroup(s, group) {
  if (s.gallery) {
    return;
  }
  const opener = document.activeElement;
  if (group) {
    await selectGroup(s, group);
  }
  if (s.ids.length === 0) {
    return;
  }
  opener?.focus?.();  // the gallery gives the focus back to what opened it
  openGallery(s, { selectGroup: (next) => selectGroup(s, next), reload: () => reload(s), saveRegion: () => saveSelection(s, () => reloadRegions(s)), clear: () => s.map.m.hooks.onPick([], false), closed: () => paintBar(s) }, group);
}

/**
 * Draw the map and the Regions panel again.
 * @param {Object} s - the state of the tab.
 */
function repaintMap(s) {
  s.map.repaint();
  s.regionsPanel.paint();
  const bare = s.map.m.data?.reason === "not_embedded";  // the map shows one empty state; nothing to search or draw yet
  s.side.hidden = bare;
  s.summaryLine.hidden = bare && (s.summary?.count ?? 0) === 0;
  repaintHead(s);
}

/**
 * Take a pick on the map as the selection (Shift adds to it).
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images picked.
 * @param {boolean} additive - whether to add them to the selection.
 */
function pickFromMap(s, ids, additive) {
  s.draftIds = [];
  s.map.m.chosenRegions.clear();
  const cluster = s.map.m.focusCluster;
  const source = cluster === null ? t("ui.curation.source.map") : t("ui.curation.source.cluster", { id: cluster + 1 });
  select(s, additive ? [...new Set([...s.ids, ...ids])] : ids, ids.length > 0 ? source : "");
}

/**
 * Take the images inside a drawn shape as the selection: it is a draft until the person saves it as a region.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images inside the shape.
 */
function draftFromMap(s, ids) {
  s.draftIds = ids;
  s.map.m.chosenRegions.clear();
  select(s, ids, t("ui.curation.source.shape"));
}

/**
 * Move a handle of the region being reshaped.
 * @param {Object} s - the state of the tab.
 * @param {number} index - the handle.
 * @param {[number, number]} world - where it is now.
 */
function editFromMap(s, index, world) {
  moveHandle(s.map.m.editing, index, world);
}

/**
 * Read the saved regions and draw them.
 * @param {Object} s - the state of the tab.
 * @returns {Promise<void>} resolves when drawn.
 */
async function reloadRegions(s) {
  try {
    const answer = await readRegions(s.project.id);
    s.regions = answer.regions;
    s.regionNext = answer.next;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.regions = [];
  }
  s.map.m.chosenRegions = new Set([...s.map.m.chosenRegions].filter((id) => s.regions.some((region) => region.id === id)));
  s.map.m.visibleRegions = new Set(s.regions.map((region) => region.id));
  repaintMap(s);
}

/**
 * Show or hide the tab, as the checks or as the map; the first time it is shown the findings are read.
 * @param {Object} s - the state of the tab.
 * @param {boolean} on - whether the tab is the one shown.
 * @param {string} [mode] - "checks" (the Curation tab) or "map" (the Map tab).
 */
function show(s, on, mode = CHECKS_MODE) {
  s.visible = on;
  s.element.hidden = !on;
  if (on && mode !== s.mode) {
    s.mode = mode;
    arrange(s);
    paintSummary(s);  // the empty selection says what to do in the tab shown
  }
  if (on && !s.loaded) {
    s.loaded = true;
    const place = takeCurationPlace(s.project.id);  // coming back from Label: the same check, scope and limits
    if (place !== null) {
      Object.assign(s, { check: place.check, checkPicked: true, task: place.task, limits: { ...place.limits } });
    }
    reload(s).then(() => place !== null && restorePlace(s, place));
    attachHealth(s, healthHooks(s));
  }
}

/**
 * Bring back the selection, the gallery and the image a kept place was left at.
 * @param {Object} s - the state of the tab.
 * @param {Object} place - the place (`takeCurationPlace`).
 * @returns {Promise<void>} resolves when they are shown.
 */
async function restorePlace(s, place) {
  if (place.group === null) {
    await select(s, place.ids, place.source);
  }
  if (!place.gallery) {
    if (place.group !== null) {
      await selectGroup(s, place.group);
    }
    await focusImage(s.grid, place.index);
    return;
  }
  await openGroup(s, place.group);
  await s.gallery?.filled;
  await focusImage(s.gallery?.grid, place.index);
}

/**
 * Put the focus on an image of a grid, reading its page first.
 * @param {Object|undefined} grid - the grid, when there is one.
 * @param {number} index - the position of the image (nothing happens when it left the list: below 0).
 * @returns {Promise<void>} resolves when it has the focus.
 */
async function focusImage(grid, index) {
  if (grid && index >= 0 && (await grid.loadAt(index))) {
    grid.focusIndex(index);
  }
}

/**
 * Read every part again and draw.
 * @param {Object} s - the state of the tab.
 * @returns {Promise<void>} resolves when drawn.
 */
async function reload(s) {
  s.generation += 1;
  const mine = s.generation;
  const [parts, excluded] = await Promise.all([readCuration(s.project.id, s.project.type, s.limits, s.task), readExcluded(s)]);
  if (mine !== s.generation) {
    return;
  }
  s.parts = { ...parts, excluded };
  const mapLoaded = s.map.load();  // a large map takes a while: the tiles and the checks are drawn without waiting for it
  await Promise.all([refreshSelection(s), reloadRegions(s), refreshPicks(s)]);
  paint(s);
  followCheck(s, () => paintChecks(s));  // a large type is checked by a job: read again when it ends
  measureNew(s, healthHooks(s));  // images never measured: the health check runs by itself
  await mapLoaded;
  if (mine === s.generation) {
    repaintMap(s);
  }
}

/**
 * Read the tab again after one of its actions changed images, and tell the page around it.
 * @param {Object} s - the state of the tab.
 */
function afterAction(s) {
  reload(s);
  s.onChanged();
}

/**
 * Draw the whole tab.
 * @param {Object} s - the state of the tab.
 */
function paint(s) {
  s.tilesRow.setAttribute("aria-label", t("ui.curation.checks"));
  paintScope(s);
  drawTiles(s, s.tilesRow, (check) => setCheck(s, check));
  paintPanel(s);
  paintSummary(s);
  paintBar(s);
  repaintMap(s);
  redecorateFindings(s);
}

/**
 * Fill the scope select with all tasks and each task, keeping the choice. With one task, which holds every image, the
 * field is hidden: both choices would show the same images.
 * @param {Object} s - the state of the tab.
 */
function paintScope(s) {
  const tasks = s.getTasks();
  s.scopeLabel.hidden = tasks.length < 2 && s.task === null;
  repaintHead(s);
  const options = [el("option", { value: "", text: t("ui.curation.scope_all") }), ...tasks.map((task) => el("option", { value: String(task.id), text: task.name }))];
  s.scopeSelect.replaceChildren(...options);
  s.scopeSelect.value = s.task === null ? "" : String(s.task);
  s.scopeLabel.querySelector("span").textContent = t("ui.curation.scope");
  s.scopeSelect.setAttribute("aria-label", t("ui.curation.scope"));
  s.search.refresh();
}

/**
 * Take the scope chosen in the select.
 * @param {Object} s - the state of the tab.
 */
function setScope(s) {
  s.task = s.scopeSelect.value === "" ? null : Number(s.scopeSelect.value);
  s.picks = null;
  s.excludedView = freshExcluded();
  paint(s);
  reloadExcluded(s, () => paintChecks(s));
  reloadHealth(s, () => paintChecks(s));  // the server counts the health tiles of the scope
  reloadFindings(s, () => paintChecks(s));  // and the groups of the scope
  reloadMislabels(s, () => paintChecks(s));  // and the possible mislabels of the scope
  s.map.load().then(() => repaintMap(s));
  narrowSelection(s);
}

/**
 * Keep in the selection only the images of the new scope, and say how many left it.
 * @param {Object} s - the state of the tab.
 * @returns {Promise<void>} resolves when the selection line, the bar and the grid are drawn again.
 */
async function narrowSelection(s) {
  if (s.ids.length === 0) {
    return;
  }
  const before = s.ids.length;
  await refreshSelection(s);
  s.outOfScope = before - s.ids.length;
  s.map.select(s.ids);
  paintSummary(s);
  paintBar(s);
  s.regionsPanel.paint();
}

/**
 * Draw the tiles and the panel of the active check again (after the excluded images of the scope were read).
 * @param {Object} s - the state of the tab.
 */
function paintChecks(s) {
  drawTiles(s, s.tilesRow, (check) => setCheck(s, check));
  paintPanel(s);
}

/**
 * Make a check the active one.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the check.
 */
function setCheck(s, check) {
  s.check = check;
  s.checkPicked = true;
  paint(s);
  s.panel.scrollIntoView?.({ block: "nearest" });  // the panel sits under the tiles: a tile brings it into view
}

/**
 * Draw the panel of the active check.
 * @param {Object} s - the state of the tab.
 */
function paintPanel(s) {
  const act = {
    select: (ids) => select(s, ids, checkLabel(s.check)),
    excludeRest: (ids) => excludeNow(s, ids, "duplicate", () => reload(s)),
    trashRest: (ids) => trashNow(s, ids, () => afterAction(s)),  // the images leave the project: its counts change
    paint: () => paintPanel(s),
    restore: (ids) => restoreNow(s, ids, () => Promise.all([reloadExcluded(s, () => paintChecks(s)), reload(s)])),
    excludedPage: (step) => turnExcluded(s, step, () => paintChecks(s)),
    runHealth: () => runHealth(s, healthHooks(s)),
    setLimit: (name, value) => setLimit(s, name, value),
    moreHealth: (check) => moreHealth(s, check, () => s.check === check && paintPanel(s)),
    moreMislabels: () => moreMislabels(s, () => s.check === "mislabels" && paintPanel(s)),
    moreGroups: (check) => moreGroups(s, check, () => s.check === check && paintPanel(s)),
    pick: (count) => pick(s, count),
  };
  const body = bodyOf(s, act);
  s.panel.replaceChildren(el("h3", { class: "cur-panel-title", text: checkLabel(s.check) }), helpOf(s.check), body);
}

/**
 * Draw the help of a check: one sentence, with the rest behind a toggle.
 * @param {string} check - the check.
 * @returns {HTMLElement} the help.
 */
function helpOf(check) {
  const more = checkMore(check);
  const help = el("p", { class: "muted", text: checkHelp(check) });
  if (more === null) {
    return help;
  }
  const detail = el("details", { class: "cur-help-more" }, el("summary", { text: t("ui.curation.more_toggle") }), el("p", { class: "muted", text: more }));
  return el("div", { class: "cur-help" }, help, detail);
}

/**
 * Draw the body of the panel for the active check.
 * @param {Object} s - the state of the tab.
 * @param {Object} act - the actions of the tab.
 * @returns {HTMLElement} the body.
 */
function bodyOf(s, act) {
  if (s.check === "leaks" || s.check === "duplicates" || s.check === "similar") {
    return drawGroups(s, s.check, act);
  }
  if (s.check === "mislabels") {
    return drawMislabels(s, act);
  }
  if (s.check === "picks") {
    return drawPicks(s, act);
  }
  if (s.check === "excluded") {
    return drawExcluded(s, act);
  }
  return HEALTH_ISSUES[s.check] ? drawHealth(s, s.check, act) : el("p");
}

/**
 * Make some images the selection and show them.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {string} [source] - where they came from (a check, a cluster, a region, a drawn shape), for the line
 *   above the grid.
 * @returns {Promise<void>} resolves when the grid is loading them.
 */
async function select(s, ids, source = "") {
  leaveSearch(s, source);
  s.ids = ids;
  s.source = source;
  s.outOfScope = 0;
  s.map.select(ids);
  await refreshSelection(s);
  paintSummary(s);
  paintBar(s);
  s.regionsPanel.paint();
}

/**
 * Write the line that says what is selected.
 * @param {Object} s - the state of the tab.
 */
function paintSummary(s) {
  const summary = s.summary;
  const left = s.outOfScope > 0 ? t("ui.curation.left_scope", { count: s.outOfScope }) : "";
  s.gridLine.textContent = gridLineText(s);
  s.gridLine.hidden = s.gridLine.textContent === "";
  if (summary === null || summary.count === 0) {
    s.summaryLine.replaceChildren(emptySelection(s), left ? el("span", { text: ` ${left}` }) : "");
    return;
  }
  s.summaryLine.textContent = `${selectedText(summary)}${left ? `. ${left}` : ""}`;
}

/**
 * Say what is selected: the parts above zero, then the classes among the taught images when there are some.
 * @param {{count: number, taught: number, measure: number, in_progress: number, unlabeled: number, classes: string[]}} summary - the
 *   selection, as `/curation/selection` gives it.
 * @returns {string} for example "2 selected: 1 kept to measure, 1 unlabeled".
 */
export function selectedText(summary) {
  const parts = Object.entries(SELECTED_PARTS)
    .filter(([role]) => summary[role] > 0)
    .map(([role, key]) => t(key, { count: summary[role], shown: formatNumber(summary[role]) }));
  const text = t("ui.curation.selected_summary", { count: summary.count, shown: formatNumber(summary.count), parts: parts.join(", ") });
  const classes = summary.classes.length;
  return classes > 0 ? `${text}; ${t("ui.curation.class_count", { count: classes, shown: formatNumber(classes) })}` : text;
}

/**
 * Draw the action bar for what is selected.
 * @param {Object} s - the state of the tab.
 */
function paintBar(s) {
  s.bar?.paint();
}

/**
 * Give what the health run needs from the tab: to draw the tiles and the panel, and to read the findings again.
 * @param {Object} s - the state of the tab.
 * @returns {{paint: Function, reload: Function}} the hooks.
 */
function healthHooks(s) {
  return { paint: () => paintChecks(s), reload: () => reload(s) };
}

/**
 * Change a health threshold and read the findings again after a pause.
 * @param {Object} s - the state of the tab.
 * @param {string} name - the threshold.
 * @param {number} value - its new value.
 */
function setLimit(s, name, value) {
  s.limits[name] = value;
  s.limitLater ??= new Debounce(() => reload(s), LIMIT_DEBOUNCE_MS);
  s.limitLater.run();
}

/**
 * Pick diverse images to label next.
 * @param {Object} s - the state of the tab.
 * @param {number} count - how many.
 * @returns {Promise<void>} resolves when drawn.
 */
async function pick(s, count) {
  s.pickCount = count;
  savePickCount(s.project.id, s.project.type, count);
  try {
    s.picks = await readPicks(s.project.id, s.project.type, count, s.task);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(t("ui.error.network"), { kind: "error" });
    return;
  }
  paint(s);
}
