/**
 * "Learn from examples" as a command of the page (the command palette, docs/UX.md section 3): it does what the button
 * of the panel does, and says why when the button is off.
 * @module components/learn-command
 */

import { t } from "../shell/i18n.js";
import { registerScopedHotkeys } from "../shell/hotkeys.js";
import { showToast } from "../shell/toast.js";

/**
 * Register the command of a Learn panel; it goes away when the person leaves the page.
 * @param {HTMLButtonElement} button - the button of the panel.
 * @param {HTMLElement} reason - the line beside the button that says why it is off.
 * @param {Function} act - what the button does.
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 */
export function registerLearnCommand(button, reason, act, signal) {
  const handler = () => (button.disabled ? showToast(reason.textContent || t("ui.learn.help"), { kind: "info", plain: true }) : act());
  registerScopedHotkeys([{ id: "page.learn", label: "", description: () => t("ui.learn.card"), handler }], signal);
}
