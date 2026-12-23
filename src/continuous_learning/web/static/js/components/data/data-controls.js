/**
 * The small controls of the Data page: the thumbnail size, the two tabs, the button that folds the filters on a
 * phone, and the texts again after a language change.
 * @module components/data/data-controls
 */

import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { paintFlagsLanguage } from "./data-flags.js";
import { paintMenus } from "./data-menus.js";
import { paint } from "./data-paint.js";
import { showReport } from "./data-import.js";
import { showTab } from "./data-scope.js";
import { SIZES, SIZE_KEY } from "./data-state.js";

/**
 * Show which thumbnail size is chosen and give it to the grid.
 * @param {Object} s - the state of the page.
 * @param {number} value - one of `SIZES`.
 */
function setSize(s, value) {
  s.grid.setSize(value);
  for (const button of s.sizeButtons) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.size) === value));
  }
}

/**
 * Take the size a button of the size control asks for and remember it.
 * @param {Object} s - the state of the page.
 * @param {HTMLElement} button - the button.
 */
function pickSize(s, button) {
  writeSetting(SIZE_KEY, button.dataset.size);
  setSize(s, Number(button.dataset.size));
}

/**
 * Open or fold the filters (the button of a narrow screen).
 * @param {Object} s - the state of the page.
 * @param {Event} event - the click.
 */
function toggleFilters(s, event) {
  const bar = s.q(".library-bar");
  const open = !bar.hasAttribute("data-open");
  bar.toggleAttribute("data-open", open);
  event.currentTarget.setAttribute("aria-expanded", String(open));
}

/**
 * Move between the tabs with the arrow keys.
 * @param {Object} s - the state of the page.
 * @param {KeyboardEvent} event - the key.
 */
function walkTabs(s, event) {
  const order = [...s.root.querySelectorAll("[data-tab]")];
  const at = order.findIndex((button) => button.dataset.tab === s.tab);
  const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  const edge = { Home: 0, End: order.length - 1 }[event.key];
  if (move !== undefined || edge !== undefined) {
    event.preventDefault();
    const next = order[edge ?? (at + move + order.length) % order.length];
    showTab(s, next.dataset.tab);
    next.focus();
  }
}

/**
 * Wire the thumbnail size, the tabs and the button that folds the filters.
 * @param {Object} s - the state of the page.
 */
export function wireControls(s) {
  const { q, signal } = s;
  s.sizeButtons = [...q("#thumb-size").querySelectorAll("button")];
  const saved = Number(readSetting(SIZE_KEY, "8"));
  setSize(s, SIZES.reduce((best, value) => (Math.abs(value - saved) < Math.abs(best - saved) ? value : best)));
  for (const button of s.sizeButtons) {
    button.addEventListener("click", () => pickSize(s, button), { signal });
  }
  for (const button of s.root.querySelectorAll("[data-tab]")) {
    button.addEventListener("click", () => showTab(s, button.dataset.tab), { signal });
  }
  q("#filters-toggle").addEventListener("click", (event) => toggleFilters(s, event), { signal });
  q("#data-tabs").addEventListener("keydown", (event) => walkTabs(s, event), { signal });
}

/**
 * Write the texts of the page again, in the new language.
 * @param {Object} s - the state of the page.
 */
export function paintLanguage(s) {
  paint(s);
  s.curation?.repaint();
  paintMenus(s);
  s.taskPanel.refresh();
  s.scopeBar.refresh();
  s.imageSearch.refresh();
  s.idsChip.refresh();
  s.textSearch.refresh();
  s.search.refresh();
  s.filters.refresh();
  paintFlagsLanguage(s);
  s.reviewFilter.refresh();
  s.legend.refresh();
  s.inLabel.textContent = t("ui.review.in_label");
  s.learn.refreshTexts();
  s.referenceBar.refresh();
  s.progress.refresh();
  s.exportCard.refresh();
  s.grid.refresh();
  s.outlines.refresh();
  if (s.shownReport) {
    showReport(s, s.shownReport.report, s.shownReport.skipped, s.shownReport.collapsed);
  }
}
