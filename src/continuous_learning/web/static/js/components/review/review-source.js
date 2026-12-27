/**
 * The line of the model of the review filter: the version the suggestions come from ("From model m3 (current)"), the
 * offer to show the suggestions of a newer version with its Show button (Shift+N), or, in "Suggestions to review",
 * that their version no longer exists, with Clear suggestions. It changes in place: nothing below it moves and focus
 * is not taken.
 * @module components/review/review-source
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { orphanParts } from "./review-orphans.js";

/**
 * Build the Show button of the line of a newer version.
 * @param {Object} s - the state of the filter.
 * @param {boolean} failed - the last Show failed (the button says Retry).
 * @param {boolean} showing - the list is loading.
 * @returns {HTMLElement} the button.
 */
function showButton(s, failed, showing) {
  return el(
    "button",
    {
      type: "button",
      class: "btn btn-secondary btn-sm review-show",
      disabled: showing,
      "aria-keyshortcuts": "Shift+N",
      title: failed ? null : t("ui.review.newer.key_help", { key: t("ui.review.newer.key") }),
      onclick: () => show(s),
    },
    showing ? el("span", { class: "review-show-spin", "aria-hidden": "true" }, icon("spinner")) : null,
    el("span", { text: t(failed ? "ui.retry" : showing ? "ui.review.newer.showing" : "ui.review.newer.show") }),
    failed || showing ? null : el("kbd", { class: "review-show-key", text: t("ui.review.newer.key"), "aria-hidden": "true" }),
  );
}

/**
 * Draw the line of the model: the version the suggestions come from, the offer to show a newer one, or (in
 * "Suggestions to review") that their version no longer exists, with Clear suggestions.
 * @param {Object} s - the state of the filter.
 */
export function paintSource(s) {
  const { model, newer } = s;
  // suggestions whose version no longer exists: the line says so in "Suggestions to review", with Clear suggestions
  const orphaned = newer === null && Boolean(s.counts?.orphaned) && s.state.segment === "review";
  s.source.hidden = model === null && newer === null && !orphaned;
  s.source.classList.toggle("is-newer", newer !== null || orphaned);
  s.source.classList.toggle("is-quiet", newer === null && !orphaned);  // "From model m3 (current)" is the tooltip of the segment
  const reviewSegment = s.segments.querySelector(".is-review:not([aria-disabled])");
  if (reviewSegment) {
    reviewSegment.title = s.counts?.orphaned ? t("ui.review.orphaned.text") : model === null ? "" : t("ui.review.source", { model });
  }
  if (orphaned) {
    s.source.replaceChildren(...orphanParts(s.onClear, s.counts.to_review ?? 0));
    return;
  }
  if (newer === null) {
    const said = s.justShown === null ? [] : [el("span", { class: "sr-only", text: t("ui.review.newer.shown", { model: s.justShown }) })];
    s.source.replaceChildren(...said, el("span", { class: "review-source-text", text: model === null ? "" : t("ui.review.source", { model }) }));
    return;
  }
  const failed = s.showState === "failed";
  const said = failed ? t("ui.review.newer.failed") : t("ui.review.newer.text", { model: newer });
  s.source.replaceChildren(
    el("span", { class: "review-source-icon", "aria-hidden": "true" }, icon(failed ? "warning" : "info")),
    el("span", { class: "review-source-text", text: said, title: said }),  // the title: the line can end in an ellipsis
    showButton(s, failed, s.showState === "showing"),
  );
}

/**
 * Show the suggestions of the newer version (the Show button, or Shift+N): the page reloads the list in place.
 * @param {Object} s - the state of the filter.
 * @returns {Promise<void>} resolves when the page answered.
 */
export async function show(s) {
  if (s.newer === null || s.showState === "showing" || !s.onShow) {
    return;
  }
  const shown = s.newer;
  s.showState = "showing";
  paintSource(s);
  try {
    await s.onShow(shown);
    s.showState = "idle";
    s.justShown = shown;
    if (s.newer === shown) {
      s.newer = null;
    }
    s.model = shown;
  } catch (error) {
    s.showState = "failed";
  }
  paintSource(s);
}
