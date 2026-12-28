/**
 * The tiles of Curation: one button per check with its count and its share, each a toggle that makes it the
 * active check. A check with no count yet shows a dash and says what gives it (a button, or why it cannot count),
 * so the row never moves; a check that does not apply to the annotation type has no tile.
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
const NO_COUNT = "\u2013";  // the figure of a check with no count yet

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
  if (check === "mislabels" && labelCheck?.reason !== "not_embedded") {
    return t(labelCheck?.reason === "not_enough" ? "ui.curation.mislabels_not_enough" : "ui.curation.unavailable");
  }
  if (check === "excluded" || (findings === null && check !== "mislabels")) {
    return t("ui.curation.unavailable");
  }
  if (check === "similar" && findings.ready) {
    return t("ui.curation.similar_not_ready");
  }
  return check === "picks" && findings.ready ? use("ui.curation.picks_run") : use("ui.curation.embed_run");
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
  const figure = count === null ? (running ? t("ui.curation.running") : NO_COUNT) : formatNumber(count);
  const find = count === null && !running ? pendingText(s, check) : checkFind(check);  // the card says what gives the count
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
    el("span", { class: "cur-tile-text" }, el("span", { class: `cur-tile-count${count === null ? " is-pending" : ""}${running ? " is-running" : ""}`, text: figure }), el("span", { class: "cur-tile-label", text: checkLabel(check) }), el("span", { class: "cur-tile-find", text: find })),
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
  const shown = CHECKS.filter((check) => check !== "mislabels" || s.parts.labelCheck?.supported !== false);  // not for this type
  row.replaceChildren(...shown.map((check) => tile(s, check, counts[check], onPick)));
}
