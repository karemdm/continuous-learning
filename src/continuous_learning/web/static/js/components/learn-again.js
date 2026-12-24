/**
 * The question asked when a learning would only copy a version: no label changed since the newest version of
 * the same family and settings (the server answers `nothing_new`). The person can still learn again on purpose.
 * @module components/learn-again
 */

import { askDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Ask whether to learn again although nothing changed since a version.
 * @param {Object} params - `{model}` of the `nothing_new` error: the version the learning would copy.
 * @returns {Promise<boolean>} true when the person chose to learn again anyway.
 */
export function askLearnAgain(params) {
  return askDialog({
    title: t("ui.learn.same.title"),
    body: el("div", { class: "form" }, el("p", { text: t("ui.learn.same.body", { model: params?.model }) })),
    action: { label: t("ui.learn.same.confirm") },
  });
}
