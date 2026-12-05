/**
 * The empty state of a page whose models are not available yet for the annotation type of the project (for example
 * Models and Evaluate of a detection project): a title that says what is missing, one sentence that says what already
 * works (labeling, importing and exporting its annotations), a button to Label and a link to Data. It is not an
 * error, so it has no error colour and does not send the person away from the project.
 * @module components/type-soon
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { projectHref } from "../shell/routes.js";

/** The error code the API answers when the annotation type has no models yet. */
export const TYPE_NOT_AVAILABLE = "type_not_available";

/** The title of each page that can show the empty state. */
const TITLE = { models: "ui.type_soon.title.models", evaluate: "ui.type_soon.title.evaluate", label: "ui.type_soon.title.label" };
/** The sentence of each page that does not say the generic one. */
const TEXT = { label: "ui.type_soon.text.label" };

/**
 * Tell whether an error only means that the annotation type has no models yet.
 * @param {Error} error - what a request threw.
 * @returns {boolean} true for `type_not_available`.
 */
export function isTypeSoon(error) {
  return error?.code === TYPE_NOT_AVAILABLE;
}

/**
 * Draw the empty state of the page.
 * @param {string} projectId - the project.
 * @param {string} page - "models", "evaluate" or "label": the page that has nothing to show (it names the title).
 * @returns {HTMLElement} the empty state: icon, title, one sentence, a primary button to Label and a link to Data (on
 *   Label itself, only a primary button to Data).
 */
export function drawTypeSoon(projectId, page) {
  return el(
    "section",
    { class: "empty type-soon-state", "aria-labelledby": "type-soon-title" },
    el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("box")),
    el("h2", { id: "type-soon-title", text: t(TITLE[page]) }),
    el("p", { text: t(TEXT[page] ?? "ui.type_soon.text") }),
    page === "label" ? null : el("a", { class: "btn btn-primary", href: projectHref(projectId, "label"), text: t("ui.type_soon.label") }),
    el("a", { class: page === "label" ? "btn btn-primary" : "btn-link", href: projectHref(projectId, "data"), text: t("ui.type_soon.data") }),
  );
}
