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
import { CHECKS, ICONS, TONES, countChecks } from "./curation-state.js";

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
  const bar = el("span", { class: "cur-tile-bar", "aria-hidden": "true" }, el("span", { style: `inline-size:${share}%` }));
  const figure = count === null ? t("ui.curation.not_run") : formatNumber(count);
  return el(
    "button",
    { type: "button", class: `cur-tile${count === 0 ? " is-empty" : ""}`, "data-tone": TONES[check], "data-check": check, title: checkFind(check), "aria-pressed": String(s.check === check), onclick: () => onPick(check) },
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
  row.replaceChildren(...CHECKS.map((check) => tile(s, check, counts[check], onPick)));
}
