/**
 * The tiles of Curation: one button per check with its count and its share, each a toggle that makes it the
 * active check. A check the server cannot count yet shows "Not run" instead of a number, so the row never moves.
 * @module components/curation/curation-tiles
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { checkFind, checkLabel } from "./curation-text.js";
import { groupsTotal } from "./curation-groups.js";
import { CHECKS, HEALTH_ISSUES, ICONS, TONES, countChecks } from "./curation-state.js";

/** The checks that count groups of images, not images: their tooltip also says how many images. */
const GROUP_CHECKS = new Set(["leaks", "duplicates", "similar"]);

/**
 * Give the tooltip of a tile: what the check finds and, for a check of groups, how many groups and images.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the check of the tile.
 * @param {number|null} count - its count, or null when it has not run.
 * @returns {string} the tooltip.
 */
function tileTitle(s, check, count) {
  if (count === null || !GROUP_CHECKS.has(check)) {
    return checkFind(check);
  }
  return `${checkFind(check)}: ${groupsTotal(count, s.parts.findings.images[check])}`;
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
  const share = count === null ? 0 : Math.min(100, Math.round((100 * count) / total));
  // no share before the check counted: an empty track would read as "none found"
  const bar = el("span", { class: `cur-tile-bar${count === null ? " is-unknown" : ""}`, "aria-hidden": "true" }, el("span", { style: `inline-size:${share}%` }));
  const checking = check === "mislabels" && s.parts.labelCheck?.reason === "checking";
  const running = count === null && (checking || (Boolean(s.healthJob) && check in HEALTH_ISSUES));
  const figure = count === null ? t(running ? "ui.curation.running" : "ui.curation.not_run") : formatNumber(count);
  const attributes = {
    type: "button",
    class: `cur-tile${count === 0 ? " is-empty" : ""}`,
    "data-tone": TONES[check],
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
    el("span", { class: "cur-tile-text" }, el("span", { class: `cur-tile-count${count === null ? " is-not-run" : ""}`, text: figure }), el("span", { class: "cur-tile-label", text: checkLabel(check) }), el("span", { class: "cur-tile-find", text: checkFind(check) })),
    bar,
  );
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
  row.replaceChildren(...CHECKS.map((check) => tile(s, check, counts[check], onPick)));
}
