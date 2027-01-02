/**
 * The tiles of Curation: one button per check with its count and its share, each a toggle that makes it the
 * active check. A check with no count yet shows a dash and says what gives it (a button, or why it cannot count),
 * except the checks that wait for the embeddings: they have no tile, and one line names them with the button that opens the
 * Map, where the embeddings are made. The
 * icon takes the colour of a warning only when the check found something, and the check shown first is one with a
 * count. A count of groups made on some images of the scope only (the embeddings are still being made) says on how
 * many, until the tab reads the findings again. A check that does not apply to the annotation type has no tile.
 * @module components/curation/curation-tiles
 */

import { el } from "../../shell/dom.js";
import { formatList, formatNumber } from "../../shell/format.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { checkFind, checkLabel } from "./curation-text.js";
import { groupsTotal } from "./curation-groups.js";
import { CHECKS, HEALTH_ISSUES, ICONS, TONES, countChecks } from "./curation-state.js";

/** The checks that count groups of images, not images: their tooltip also says how many images. */
const GROUP_CHECKS = new Set(["leaks", "duplicates", "similar"]);
const NO_COUNT = "\u2013";  // the figure of a check with no count yet

/**
 * Tell whether a check has no count only because the images are not embedded yet.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the check.
 * @returns {boolean} true when embedding the images would give it its count.
 */
function needsEmbeddings(s, check) {
  const { findings, labelCheck } = s.parts;
  if (check in HEALTH_ISSUES || check === "excluded") {
    return false;
  }
  if (check === "mislabels") {
    return labelCheck?.reason === "not_embedded";
  }
  return findings !== null && !findings.ready;
}

/**
 * Say what gives a check its count while it has none: the button to press, or why it cannot count.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the check.
 * @returns {string} the translated line.
 */
export function pendingText(s, check) {
  const { findings, labelCheck } = s.parts;
  const use = (key) => t("ui.curation.tile_use", { action: t(key) });
  if (check in HEALTH_ISSUES) {
    return use("ui.curation.health_run");
  }
  if (check === "mislabels") {
    return t(labelCheck?.reason === "not_enough" ? "ui.curation.mislabels_not_enough" : "ui.curation.unavailable");
  }
  if (check === "excluded" || findings === null) {
    return t("ui.curation.unavailable");
  }
  return check === "similar" ? t("ui.curation.similar_not_ready") : use("ui.curation.picks_run");
}

/**
 * Give the findings of a check of groups that cover only some images of the scope: the groups were made on the images
 * embedded so far (the embeddings are still being made, or images came after them), so its count is partial.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the check.
 * @returns {Object|null} the findings (`covered` of `scope_images`), or null when the count covers every image.
 */
function partialFindings(s, check) {
  const { findings } = s.parts;
  return GROUP_CHECKS.has(check) && findings?.ready && findings.covered < findings.scope_images ? findings : null;
}

/**
 * Say on how many images of the scope a partial count was made.
 * @param {Object} findings - the findings (`covered`, `scope_images`).
 * @returns {string} the translated line.
 */
function partialText(findings) {
  return t("ui.curation.tile_partial", { covered: formatNumber(findings.covered), total: formatNumber(findings.scope_images) });
}

/**
 * Choose the check shown first while the person has not pressed a tile: the first one that found something, else
 * the first one that has a count, so the list under the tiles never opens on a check that has not run.
 * @param {Object} s - the state of the tab.
 * @param {string[]} shown - the checks that have a tile, in order.
 * @param {Object<string, number|null>} counts - the count of each check.
 */
function settleCheck(s, shown, counts) {
  if (s.checkPicked) {
    return;
  }
  const found = shown.find((check) => counts[check] > 0) ?? shown.find((check) => counts[check] !== null);
  if (found !== undefined) {
    s.check = found;
    s.checkPicked = counts[found] > 0;  // once a check found something the choice stays, even when others count later
  }
}

/**
 * Give the tooltip of a tile: what the check finds and, for a check of groups, how many groups and images.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the check of the tile.
 * @param {number|null} count - its count, or null when it has not run.
 * @returns {string} the tooltip.
 */
function tileTitle(s, check, count) {
  if (count === null) {
    return `${checkFind(check)}: ${pendingText(s, check)}`;
  }
  if (!GROUP_CHECKS.has(check)) {
    return checkFind(check);
  }
  const partial = partialFindings(s, check);
  return `${checkFind(check)}: ${groupsTotal(count, s.parts.findings.images[check])}${partial ? `. ${partialText(partial)}` : ""}`;
}

/**
 * Draw one tile.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the check of the tile.
 * @param {number|null} count - how many images it found in the scope, or null when it has not run.
 * @param {Function} onPick - called with the check when the tile is pressed.
 * @returns {HTMLElement} the button.
 */
function tile(s, check, count, onPick) {
  const total = Math.max(1, s.getTotal());
  const checking = check === "mislabels" && s.parts.labelCheck?.reason === "checking";
  const running = count === null && (checking || (Boolean(s.healthJob) && check in HEALTH_ISSUES));
  const done = running && !checking ? s.healthJob.progress ?? {} : {};
  const measured = done.total > 0;  // the job says how far it is: the tile shows it, not a word
  const share = measured ? Math.min(100, Math.round((100 * done.done) / done.total)) : count === null ? 0 : Math.min(100, Math.round((100 * count) / total));
  // no share before the check counted: an empty track would read as "none found"
  const bar = el("span", { class: `cur-tile-bar${count === null && !measured ? " is-unknown" : ""}`, "aria-hidden": "true" }, el("span", { style: `inline-size:${share}%` }));
  const runningFigure = measured ? `${formatNumber(done.done)} / ${formatNumber(done.total)}` : t("ui.curation.running");
  const figure = count === null ? (running ? runningFigure : NO_COUNT) : formatNumber(count);
  // a check with no count yet says what gives it, so the dash is not read as none found
  const waiting = count === null && !running;
  // a count made on the images embedded so far says so, until the embeddings are done and the tab reads it again
  const partial = count === null ? null : partialFindings(s, check);
  const find = partial ? partialText(partial) : waiting ? pendingText(s, check) : checkFind(check);
  const attributes = {
    type: "button",
    class: `cur-tile${count === 0 ? " is-empty" : ""}${count === null && !running ? " is-pending" : ""}${partial ? " is-partial" : ""}`,
    "data-tone": count > 0 ? TONES[check] : "neutral",  // the colour of a warning only when the check found something
    "aria-busy": running ? "true" : null,
    "data-check": check,
    title: tileTitle(s, check, count),
    "aria-pressed": String(s.check === check),
    onclick: () => onPick(check),
  };
  return el(
    "button",
    attributes,
    el("span", { class: "cur-tile-icon", "aria-hidden": "true" }, icon(ICONS[check])),
    el("span", { class: "cur-tile-text" }, el("span", { class: `cur-tile-count${count === null ? " is-pending" : ""}${running ? " is-running" : ""}`, text: figure }), el("span", { class: "cur-tile-label", text: checkLabel(check) }), el("span", { class: "cur-tile-find", text: find })),
    bar,
  );
}

/**
 * Draw the one line that names the checks waiting for the embeddings, with the button that opens the Map where they
 * are made (no button while the Map tab is not there).
 * @param {string[]} waiting - the checks with no count only because the images are not embedded yet.
 * @returns {HTMLElement} the line.
 */
function embedBanner(waiting) {
  const names = formatList(waiting.map((check) => checkLabel(check).toLowerCase()));
  const tab = document.getElementById("data-tab-map");
  const open = tab === null ? null : el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.open_map"), onclick: () => tab.click() });
  return el("div", { class: "notice cur-tiles-embed", role: "note" }, el("p", { text: t("ui.curation.tiles_need_embed", { names }) }), open);
}

/**
 * Choose how many tiles make a row so that no row ends with one tile alone: the widest row (three to five tiles)
 * that leaves the fewest empty places in the last one.
 * @param {number} count - how many tiles are drawn.
 * @returns {number} the columns of the grid.
 */
export function tileColumns(count) {
  if (count <= 5) {
    return Math.max(1, count);
  }
  const gap = (columns) => (columns - (count % columns)) % columns;
  return [5, 4, 3].reduce((best, columns) => (gap(columns) < gap(best) ? columns : best));
}

/**
 * Draw the row of tiles.
 * @param {Object} s - the state of the tab.
 * @param {HTMLElement} row - the container.
 * @param {Function} onPick - called with the check when a tile is pressed.
 */
export function drawTiles(s, row, onPick) {
  const counts = countChecks(s);
  const checking = Boolean(s.healthJob) || s.parts.labelCheck?.reason === "checking";
  if (checking) {
    row.setAttribute("aria-busy", "true");  // the counts are partial while a check runs
  } else {
    row.removeAttribute("aria-busy");
  }
  const shown = CHECKS.filter((check) => check !== "mislabels" || s.parts.labelCheck?.supported !== false);  // not for this type
  settleCheck(s, shown, counts);
  const waiting = shown.filter((check) => counts[check] === null && needsEmbeddings(s, check));
  const tiles = shown.filter((check) => !waiting.includes(check)).map((check) => tile(s, check, counts[check], onPick));
  row.style.setProperty("--cur-cols", String(tileColumns(tiles.length)));
  row.replaceChildren(...tiles, ...(waiting.length > 0 ? [embedBanner(waiting)] : []));
}
