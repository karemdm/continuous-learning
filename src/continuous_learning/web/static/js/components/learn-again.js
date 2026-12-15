/**
 * The question asked when a learning would only copy a version: no label changed since the newest version of
 * the same family and settings (the server answers `nothing_new`). The person can still learn again on purpose.
 * @module components/learn-again
 */

import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Keep the answer: the person chose to learn again.
 * @param {{answered: boolean, resolve: Function}} s - the state of the question.
 */
function agree(s) {
  s.answered = true;
  s.resolve(true);
}

/**
 * Close without an answer: nothing is learned.
 * @param {{answered: boolean, resolve: Function}} s - the state of the question.
 */
function closed(s) {
  if (!s.answered) {
    s.resolve(false);
  }
}

/**
 * Open the dialog of the question.
 * @param {Object} params - `{model}` of the `nothing_new` error.
 * @param {Function} resolve - called with the answer.
 */
function openAgain(params, resolve) {
  const s = { answered: false, resolve };
  openDialog({
    title: t("ui.learn.same.title"),
    body: el("div", { class: "form" }, el("p", { text: t("ui.learn.same.body", { model: params?.model }) })),
    actions: [{ label: t("ui.learn.same.confirm"), onClick: () => agree(s) }],
    onClose: () => closed(s),
  });
}

/**
 * Ask whether to learn again although nothing changed since a version.
 * @param {Object} params - `{model}` of the `nothing_new` error: the version the learning would copy.
 * @returns {Promise<boolean>} true when the person chose to learn again anyway.
 */
export function askLearnAgain(params) {
  return new Promise((resolve) => openAgain(params, resolve));
}
