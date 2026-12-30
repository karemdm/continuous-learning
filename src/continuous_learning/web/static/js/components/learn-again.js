/**
 * The question asked when a learning would only copy a version: no label changed since the newest version of
 * the same family and settings (the server answers `nothing_new`). The person can still learn again on purpose; when
 * the version that writes the suggestions has not seen some images, asking it to suggest for them comes first.
 * @module components/learn-again
 */

import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { suggestWords } from "./suggest-new.js";

/**
 * Ask whether to learn again although nothing changed since a version.
 * @param {Object} params - `{model}` of the `nothing_new` error: the version the learning would copy.
 * @param {{model: number, count: number}|null} [unseen] - the current version and the images it has not suggested for.
 * @returns {Promise<"again"|"suggest"|false>} what the person chose; false when the dialog was closed.
 */
export function askLearnAgain(params, unseen = null) {
  const body = unseen
    ? t("ui.learn.same.body_unseen", { model: params?.model, current: unseen.model, count: unseen.count })
    : t("ui.learn.same.body", { model: params?.model });
  return new Promise((resolve) => {
    let answer = false;
    const again = { label: t("ui.learn.same.confirm"), kind: unseen ? "secondary" : "primary", onClick: () => void (answer = "again") };
    const suggest = { label: unseen ? suggestWords(unseen.count) : "", onClick: () => void (answer = "suggest") };
    const handle = openDialog({
      title: t("ui.learn.same.title"),
      body: el("div", { class: "form" }, el("p", { text: body })),
      actions: unseen ? [again, suggest] : [again],
      onClose: () => resolve(answer),
    });
    handle.element.classList.toggle("dialog-lg", Boolean(unseen));  // three buttons: keep them on one row
  });
}
