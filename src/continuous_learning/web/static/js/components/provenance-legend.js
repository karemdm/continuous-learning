/**
 * The legend of the two chips, one sentence drawn the same everywhere (under the Label queue, in the Data toolbar,
 * in the Overview card): a sample of the solid chip of a person's label and a sample of the dashed chip of a model
 * suggestion, each with its meaning. On a narrow screen it can fold into a "?" button that opens it.
 * @module components/provenance-legend
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { placeFloating, unplaceFloating } from "./float.js";
import { createPopover } from "./popover.js";

/** The neutral colour of the sample of a person's chip (the legend is about the shape, not about a class). */
const SAMPLE = "var(--text-2)";

/**
 * Build the two samples and their texts.
 * @returns {HTMLElement[]} the items of the legend.
 */
function items() {
  return [
    el(
      "span",
      { class: "legend-item" },
      el("span", { class: "person-chip is-mini is-sample", style: `--c: ${SAMPLE}; --on-c: var(--surface)`, "aria-hidden": "true" }, el("span", { class: "person-glyph" }, icon("person"))),
      el("span", { text: t("ui.provenance.legend.person") }),
    ),
    el(
      "span",
      { class: "legend-item" },
      // the neutral chip: a dashed outline, a swatch and a short bar for the name; the level colour only lives in real chips
      el("span", { class: "suggest-chip is-mini is-sample", "aria-hidden": "true" }, el("span", { class: "legend-swatch" }), el("span", { class: "legend-bar" })),
      el("span", { text: t("ui.provenance.legend.suggestion") }),
    ),
  ];
}

/**
 * Write the texts of the legend.
 * @param {HTMLElement} body - the paragraph that holds the two samples.
 * @param {HTMLElement|null} button - the "?" button of the folded legend, or null when it is not folded.
 */
function paintLegend(body, button) {
  body.setAttribute("aria-label", t("ui.provenance.legend.title"));
  body.replaceChildren(...items());
  if (button) {
    button.querySelector(".legend-toggle-label").textContent = t("ui.provenance.legend.title");  // shown from 768 px up
    button.title = t("ui.provenance.legend.title");
    body.hidden = button.getAttribute("aria-expanded") !== "true";
  }
}

/**
 * Create the legend.
 * @param {Object} [options] - how to show it.
 * @param {boolean} [options.folded=false] - a "?" button that opens the legend under it (the Data toolbar, phones).
 * @returns {{element: HTMLElement, refresh: Function}} the legend and `refresh()` (texts again).
 */
export function createProvenanceLegend({ folded = false } = {}) {
  const body = el("p", { class: "provenance-legend" });
  const button = folded
    ? el("button", { type: "button", class: "btn btn-ghost btn-sm legend-toggle", "aria-expanded": "false" }, icon("help"), el("span", { class: "legend-toggle-label" }))
    : null;
  const element = folded ? el("div", { class: "legend-fold" }, button, body) : body;

  if (button) {
    // a floating panel: Esc, a click outside or the focus moving to something else (a dialog) closes it; it keeps
    // inside the window and closes when the page moves
    const onMove = () => popover.close(false);
    const popover = createPopover({
      wrapper: element,
      button,
      panel: body,
      onOpen() {
        body.hidden = false;
        placeFloating(body, button);
        document.addEventListener("scroll", onMove, true);
        window.addEventListener("resize", onMove);
      },
      onClose() {
        document.removeEventListener("scroll", onMove, true);
        window.removeEventListener("resize", onMove);
        unplaceFloating(body);
      },
    });
  }
  const paint = () => paintLegend(body, button);
  paint();
  return { element, refresh: paint };
}
