/**
 * The failed-save notice of the Label screens: the sign, what went wrong and the one button that helps.
 * @module components/label/label-save-error
 */

import { canRetry, errorText } from "../../shell/api.js";
import { setCurrentProject } from "../../shell/current-project.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";

/**
 * Build the content of the save state for a write that failed.
 * @param {Error} [error] - what the write rejected with.
 * @param {Function} retry - writes again (offered when the error can be retried).
 * @returns {Node[]} the warning sign, the text and, when something helps, a Retry button or a way out of a gone project.
 */
export function saveErrorNodes(error, retry) {
  const text = error?.status === 0 ? t("ui.label.save.offline") : t("ui.label.save.failed", { reason: error ? errorText(error) : "" });
  const gone = error?.code === "project_not_found";
  const action = canRetry(error)
    ? el("button", { type: "button", class: "btn btn-secondary", text: t("ui.retry"), onclick: retry })
    : gone
      ? el("a", { class: "btn btn-secondary", href: "#/projects", text: t("ui.nav.go_projects"), onclick: () => setCurrentProject(null) })
      : null;
  return [el("span", { class: "save-icon", "aria-hidden": "true" }, icon("warning")), el("span", { text }), ...(action ? [action] : [])];
}
