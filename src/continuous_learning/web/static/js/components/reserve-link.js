/**
 * The link of every "not measured" dead end (Train, Runs, Versions, Compare, Evaluate): it opens the Data page with
 * the dialog that keeps some labelled images to measure already open.
 * @module components/reserve-link
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { sectionHref } from "../shell/current-project.js";

/**
 * Give the address of the Data page that opens the "keep some to measure" dialog.
 * @returns {string} for example "#/p/p0001/data?reserve=1".
 */
export function reserveHref() {
  return sectionHref("data", null, null, { reserve: "1" });
}

/**
 * Make the link "Keep some".
 * @param {string} [kind="btn-link"] - the CSS class of the link.
 * @returns {HTMLAnchorElement} the link.
 */
export function reserveLink(kind = "btn-link") {
  return el("a", { class: `${kind} reserve-link hit`, href: reserveHref(), text: t("ui.models.boxrun.reserve") });
}
