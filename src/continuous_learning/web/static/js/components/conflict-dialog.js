/**
 * The dialog that asks what to keep when another tab saved an image first (the class Label screen and the box Label
 * screen): the sentence of the screen, the hint that any other way out keeps what was saved, and the two choices
 * (no Close button: keeping what was saved is the first choice).
 * @module components/conflict-dialog
 */

import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Open the dialog of a conflict.
 * @param {Object} options - the dialog.
 * @param {string} options.title - the title.
 * @param {string} options.text - what happened, in plain words.
 * @param {string} options.keepTheirs - the label of the first button (keep what the other tab saved).
 * @param {string} options.keepMine - the label of the second button (keep the change of this tab).
 * @param {Function} options.onKeepMine - called by the second button.
 * @param {Function} [options.onClose] - called when the dialog closes, whichever way.
 */
export function openConflict({ title, text, keepTheirs, keepMine, onKeepMine, onClose }) {
  openDialog({
    title,
    body: el("div", { class: "form" }, el("p", { text }), el("p", { class: "muted", text: t("ui.label.conflict.hint") })),
    actions: [
      { label: keepTheirs, kind: "secondary" },
      { label: keepMine, kind: "primary", onClick: onKeepMine },
    ],
    onClose,
    closeButton: false,
  });
}
