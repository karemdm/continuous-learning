/**
 * What Curation writes around the grid of the selection: the chip of the finding on each thumbnail (Leak,
 * Duplicate, Possible mislabel: Y, Blurry...), the line above the grid that names the scope and where the
 * selection came from, and the empty state with a link to each check that found something.
 * @module components/curation/curation-findings-view
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { currentLanguage, t } from "../../shell/i18n.js";
import { checkLabel } from "./curation-text.js";
import { CHECKS, countChecks } from "./curation-state.js";

const FINDING_TEXT = { leak: "ui.curation.finding.leak", duplicate: "ui.curation.finding.duplicate" };

/**
 * Add a finding to the list of an image.
 * @param {Map<string, string[]>} found - the findings by image.
 * @param {string} id - the image.
 * @param {string} text - the finding.
 */
function note(found, id, text) {
  const list = found.get(id) ?? [];
  if (!list.includes(text)) {
    list.push(text);
  }
  found.set(id, list);
}

/**
 * Collect the findings of the images the grid can show (all tasks: the chip follows the image).
 * @param {Object<string, string[]>} groups - the leaks and duplicates of the images the grid can show.
 * @param {Object<string, {name: string}>} suggested - the class the label check suggests for them.
 * @param {Object<string, string[]>} flagged - the health tiles of the images the grid can show.
 * @returns {Map<string, string[]>} the findings by image, in the order of the tiles.
 */
function collect(groups, suggested, flagged) {
  const found = new Map();
  for (const [id, names] of Object.entries(groups)) {
    names.forEach((name) => note(found, id, t(FINDING_TEXT[name])));  // `leak` before `duplicate`
  }
  for (const [id, other] of Object.entries(suggested)) {
    note(found, id, t("ui.curation.finding.mislabel", { name: other.name }));
  }
  for (const [id, tiles] of Object.entries(flagged)) {
    tiles.forEach((tile) => note(found, id, checkLabel(tile)));
  }
  return found;
}

/**
 * Give the findings of an image, collecting them again only when the chips read or the language changed.
 * @param {Object} s - the state of the tab.
 * @param {string} id - the image.
 * @returns {string[]} its findings.
 */
function findingsOf(s, id) {
  const language = currentLanguage();
  const cache = s.findingCache;
  const fresh = cache && cache.checked === s.checkFlags && cache.flagged === s.flagged
    && cache.groups === s.groupFlags && cache.language === language;
  if (!fresh) {
    const found = collect(s.groupFlags ?? {}, s.checkFlags ?? {}, s.flagged ?? {});
    s.findingCache = { checked: s.checkFlags, flagged: s.flagged, groups: s.groupFlags, language, found };
  }
  return s.findingCache.found.get(id) ?? [];
}

/**
 * Put the chip of its finding on a thumbnail of the grid (the first finding, and "+n" when there are more).
 * @param {Object} s - the state of the tab.
 * @param {HTMLElement} cell - the tile.
 * @param {{id: string}} image - its image.
 */
export function decorateFinding(s, cell, image) {
  cell.querySelector(".cur-finding")?.remove();
  const found = findingsOf(s, image.id);
  if (found.length === 0) {
    return;
  }
  const more = found.length > 1 ? el("span", { class: "cur-finding-more", text: `+${found.length - 1}` }) : null;
  cell.append(el("span", { class: "cur-finding", title: found.join(", ") }, el("span", { class: "cur-finding-name", text: found[0] }), more));
}

/**
 * Write the chip of every thumbnail drawn again (after a language change).
 * @param {Object} s - the state of the tab (`grid`).
 */
export function redecorateFindings(s) {
  for (const cell of s.grid.element.querySelectorAll("[data-index]")) {
    const image = s.grid.imageAt(Number(cell.dataset.index));
    if (image) {
      decorateFinding(s, cell, image);
    }
  }
}

/**
 * Write the line above the grid: the scope and where the selection came from, with its size.
 * @param {Object} s - the state of the tab (`task`, `getTasks`, `source`, `summary`).
 * @returns {string} the line, or "" when nothing is selected.
 */
export function gridLineText(s) {
  const count = s.summary?.count ?? 0;
  if (count === 0) {
    return "";
  }
  const task = s.task === null ? null : s.getTasks().find((item) => item.id === s.task);
  const scope = task ? task.name : t("ui.curation.scope_all");
  const source = s.source || t("ui.curation.source.images");
  return t("ui.curation.grid_line", { scope, source, count, shown: formatNumber(count) });
}

/**
 * Give the sentence of the empty selection: with the clusters hidden it never mentions a cluster.
 * @param {boolean} clusters - whether the map shows the clusters.
 * @param {boolean} found - whether a check found something (the sentence then leads to its links).
 * @returns {string} the text key.
 */
export function emptyKey(clusters, found) {
  if (clusters) {
    return found ? "ui.curation.nothing_selected" : "ui.curation.nothing_selected_plain";
  }
  return found ? "ui.curation.nothing_selected_draw" : "ui.curation.nothing_selected_draw_plain";
}

/**
 * Draw the empty state of the selection: what to do, with a link to each check that found something.
 * @param {Object} s - the state of the tab.
 * @param {Function} onCheck - called with a check when its link is pressed.
 * @returns {HTMLElement[]} the sentence and the links.
 */
export function emptySelection(s, onCheck) {
  const counts = countChecks(s);
  const found = CHECKS.filter((check) => check !== "excluded" && counts[check] > 0);
  const links = found.map((check) => el("button", { type: "button", class: "btn btn-link cur-empty-link", text: `${checkLabel(check)} (${formatNumber(counts[check])})`, onclick: () => onCheck(check) }));
  return [el("span", { text: t(emptyKey(s.map?.m.showClusters !== false, found.length > 0)) }), ...links];
}
