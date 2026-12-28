/**
 * The flag of the image on a Label screen (classes, anomaly, boxes and masks): the Flagged badge beside the name
 * above the image, and in the Info tab the flag row (an optional one-line note and Flag; with the image flagged,
 * the note and when it was flagged, and Unflag). Shift + M flags the image, or takes the flag off, at once. A flag is a "look at this
 * again"; it never changes a label nor what a model learns or how it is measured.
 * @module components/label/label-flags
 */

import { el } from "../../shell/dom.js";
import { formatDate } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { keyMatch } from "../../shell/key-catalog.js";
import { showToast } from "../../shell/toast.js";
import { UNDO_TOAST_MS } from "./label-config.js";
import { createFlagRow } from "../flag-row.js";
import { applyFlagChange, flagTitle, sendFlag } from "../image-flags.js";

/**
 * Give the text of a flag in the Info tab: when it was flagged and its note.
 * @param {{note: string, at: string}} flag - the flag.
 * @returns {string} for example "Flagged 13 Dec 2026, 22:10: check the class".
 */
function flagState(flag) {
  const when = formatDate(flag.at);
  return flag.note ? t("ui.flags.flagged_at_note", { when, note: flag.note }) : t("ui.flags.flagged_at", { when });
}

/**
 * Draw the Flagged badge of the image on screen beside its name (hidden while it is not flagged).
 * @param {HTMLElement} badge - the badge.
 * @param {{flag?: {note: string}|null}|null} image - the image on screen.
 */
function paintFlagBadge(badge, image) {
  const flag = image?.flag ?? null;
  badge.hidden = !flag;
  if (!flag) {
    badge.replaceChildren();
    return;
  }
  const title = flagTitle(flag);
  badge.title = title;
  badge.setAttribute("aria-label", title);
  badge.replaceChildren(icon("flag"), el("span", { class: "label-flag-text", text: t("ui.flags.badge") }));
}

/**
 * Write a change of flags into the images of the queue already read and draw the image on screen again.
 * @param {Object} s - the state of the screen (`queue`).
 * @param {Object} section - the flag section (`show`).
 * @param {{kind: string, ids: string[], note?: string}} change - what changed.
 */
export function onLabelFlag(s, section, change) {
  const images = [];
  for (let index = 0; s.queue.itemAt(index); index += 1) {
    images.push(s.queue.itemAt(index));
  }
  applyFlagChange(images, change);
  section.show(s.queue.current());
  s.onFlagged?.(change);  // "Check labels" opens the next image
}

/**
 * Draw the flag of the image on screen: the section of the Info tab and the badge.
 * @param {Object} parts - the parts of the section (`element`, `row` and `badge`).
 * @param {Object|null} image - the image on screen.
 */
function showFlag(parts, image) {
  parts.element.hidden = !image;
  parts.row.show(image);
  paintFlagBadge(parts.badge, image);
}

/**
 * Make the flag section of the Info tab and its badge above the image.
 * @param {Object} s - the state of the screen (`project` and, once built, `queue`).
 * @param {HTMLElement} badge - the badge beside the name of the image (`#label-flag-badge`).
 * @returns {{element: HTMLElement, show: Function, focus: Function, refresh: Function}} the section; `show(image)`
 *   draws the flag of the image on screen (null for none) and its badge, `focus()` puts the focus on the note box or
 *   on Unflag, and `refresh()` writes its texts again after a change of the language.
 */
export function labelFlagSection(s, badge) {
  const parts = { badge };
  const section = { show: (image) => showFlag(parts, image) };
  // the flag is a yes/no mark here: the text goes in the Notes tab
  parts.row = createFlagRow({
    id: "flag-note-label",
    describe: flagState,
    withNote: false,
    hint: "ui.check.flag_key",
    save: (change, failure) =>
      sendFlag(s.project.id, change, failure, (done) => onLabelFlag(s, section, done)),
  });
  parts.element = el("div", { class: "label-flag" }, parts.row.element);
  section.element = parts.element;
  section.focus = parts.row.focus;
  section.refresh = parts.row.refresh;
  return section;
}

/**
 * Flag the image on screen, or take its flag off when it has one, and say so with an Undo (in "Check labels" the
 * walk says a new flag, as it checks the image too).
 * @param {Object} s - the state of the screen (`project`, `queue`, `flag`, the section, and `flagChecks`).
 * @returns {Promise<void>} resolves when saved.
 */
export async function toggleFlag(s) {
  const image = s.queue.current();
  if (image === null) {
    return;
  }
  const was = image.flag ?? null;
  const checks = !was && Boolean(s.flagChecks?.(image));  // "Check labels" says it, with its own Undo
  const change = was ? { kind: "remove", ids: [image.id] } : { kind: "add", ids: [image.id], note: "" };
  const saved = await sendFlag(s.project.id, change, null, (done) => onLabelFlag(s, s.flag, done));
  if (!saved || checks) {
    return;
  }
  const back = was ? { kind: "add", ids: [image.id], note: was.note } : { kind: "remove", ids: [image.id] };
  showToast(t(was ? "ui.flags.toast_unflagged" : "ui.flags.toast_flagged"), {
    kind: "ok",
    plain: true,
    group: "image-flag",
    actionLabel: t("ui.label.undo"),
    onAction: () => sendFlag(s.project.id, back, null, (done) => onLabelFlag(s, s.flag, done)),
    timeout: UNDO_TOAST_MS,
  });
}

/**
 * The Flag shortcut of a Label screen: Shift + M flags the image on screen, or takes its flag off. Plain M keeps
 * its meaning (where the defect is, the polygon mode).
 * @param {Object} s - the state of the screen (`project`, `queue` and `flag`, the section).
 * @returns {Object} the shortcut, for `registerScopedHotkeys`.
 */
export function flagKey(s) {
  return {
    ...keyMatch("label.flag", () => s.queue.current() !== null),
    description: () => t("ui.label.keys.flag"),
    handler: () => toggleFlag(s),
  };
}
