/**
 * The menu Order of the review filter, in "To label" and "Suggestions to review": the usual order or "Most useful
 * first", and in "Suggestions to review" of an anomaly type "Most different first", explained in words (never a
 * number) in the popover of the "?" beside it; when the version shown kept no
 * order yet, the popover also says that the order is ready after the next learning, and the "?" is marked.
 * @module components/review/review-order
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";

/** The orders of the menu Order, the usual one first. */
const ORDERS = ["default", "useful"];

/** The order an anomaly type adds to "Suggestions to review". */
const DIFFERENT = "different";

/** The segments that have the menu Order. */
const ORDERED_SEGMENTS = ["to_label", "review"];

/**
 * Draw the menu Order, its explanation button and the explanation (one sentence per option, in words).
 * @param {Object} s - the state of the filter.
 * @param {boolean} [offered=true] - false while the segment has nothing to order ("Suggestions to review" before any
 *   suggestion).
 */
export function paintOrder(s, offered = true) {
  const shown = offered && s.ordering && ORDERED_SEGMENTS.includes(s.state.segment);
  s.orderBox.hidden = !shown;
  const orders = s.different && s.state.segment === "review" ? [...ORDERS, DIFFERENT] : ORDERS;
  const notReady = s.orderReady === false && s.state.order !== "default";
  s.orderInfo.classList.toggle("is-marked", notReady);  // the popover has a word on the order not ready yet
  if (!shown) {
    s.orderPopover.close(false);
    return;
  }
  const label = t("ui.review.order.info");
  s.orderInfo.setAttribute("aria-label", label);
  s.orderInfo.title = label;
  s.orderLabel.textContent = t("ui.review.order.label");
  s.orderSelect.replaceChildren(
    ...orders.map((order) => el("option", { value: order, text: t(`ui.review.order.${order === "default" ? s.state.segment : order}`) })),
  );
  s.orderSelect.value = orders.includes(s.state.order) ? s.state.order : "default";
  const usual = s.state.segment === "to_label" ? "to_label" : "review";
  const lines = [usual, ...orders.slice(1)].map((order) => el("p", {}, t(`ui.review.order.help_${order}`)));
  if (notReady) {
    lines.push(el("p", {}, t("ui.review.order.not_ready")));
  }
  s.orderHelp.replaceChildren(...lines);
  for (const option of s.orderSelect.options) {
    option.title = t(`ui.review.order.help_${option.value === "default" ? usual : option.value}`);
  }
}
