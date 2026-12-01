/**
 * The calm notice of a page whose models are not built yet for the annotation type of the project (for example
 * Models and Evaluate of a detection project): it says that models for the type come later, that labeling, importing
 * and exporting its annotations work now, and links to Label and Data. It is not an error, so it has no error colour
 * and does not send the person away from the project.
 * @module components/type-soon
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { projectHref } from "../shell/routes.js";

/** The error code the API answers when the annotation type has no models yet. */
export const TYPE_NOT_AVAILABLE = "type_not_available";

/**
 * Tell whether an error only means that the annotation type has no models yet.
 * @param {Error} error - what a request threw.
 * @returns {boolean} true for `type_not_available`.
 */
export function isTypeSoon(error) {
  return error?.code === TYPE_NOT_AVAILABLE;
}

/**
 * Draw the notice.
 * @param {string} projectId - the project.
 * @returns {HTMLElement} the notice, with links to Label and Data of the project.
 */
export function drawTypeSoon(projectId) {
  return el(
    "section",
    { class: "notice type-soon", "aria-labelledby": "type-soon-text" },
    el("p", { id: "type-soon-text", text: t("ui.type_soon.text") }),
    el("div", { class: "card-actions" }, el("a", { class: "btn btn-secondary", href: projectHref(projectId, "label"), text: t("ui.type_soon.label") }), el("a", { class: "btn btn-secondary", href: projectHref(projectId, "data"), text: t("ui.type_soon.data") })),
  );
}
