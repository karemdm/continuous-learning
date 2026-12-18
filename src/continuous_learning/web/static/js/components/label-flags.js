/**
 * The flag of the image on a Label screen (classes, anomaly, boxes and masks): the Flagged badge beside the name
 * above the image, and in the Info tab the flag row (an optional one-line note and Flag; with the image flagged,
 * the note and when it was flagged, and Unflag). Shift + M opens it from the keyboard. A flag is a "look at this
 * again"; it never changes a label nor what a model learns or how it is measured.
 * @module components/label-flags
 */

import { el } from "../shell/dom.js";
import { formatDate } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { keyMatch } from "../shell/key-catalog.js";
import { createFlagRow } from "./flag-row.js";
import { applyFlagChange, flagTitle, sendFlag } from "./image-flags.js";

/**
 * Give the text of a flag in the Info tab: when it was flagged and its note.
 * @param {{note: string, at: string}} flag - the flag.
 * @returns {string} for example "Flagged 13 Dec 2026, 22:10: check the class".
 */
export function flagState(flag) {
  const when = formatDate(flag.at);
  return flag.note ? t("ui.flags.flagged_at_note", { when, note: flag.note }) : t("ui.flags.flagged_at", { when });
}

/**
 * Draw the Flagged badge of the image on screen beside its name (hidden while it is not flagged).
 * @param {HTMLElement} badge - the badge.
 * @param {{flag?: {note: string}|null}|null} image - the image on screen.
 */
export function paintFlagBadge(badge, image) {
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
 * @param {Object} parts - the parts of the section (`element`, `title`, `row` and `badge`).
 * @param {Object|null} image - the image on screen.
 */
function showFlag(parts, image) {
  parts.title.textContent = t("ui.flags.title");
  parts.element.hidden = !image;
  parts.row.show(image);
  paintFlagBadge(parts.badge, image);
}

/**
 * Make the flag section of the Info tab and its badge above the image.
 * @param {Object} s - the state of the screen (`project` and, once built, `queue`).
 * @param {HTMLElement} badge - the badge beside the name of the image (`#label-flag-badge`).
 * @returns {{element: HTMLElement, show: Function, focus: Function}} the section; `show(image)` draws the flag of
 *   the image on screen (null for none) and its badge, `focus()` puts the focus on the note box or on Unflag.
 */
export function labelFlagSection(s, badge) {
  const parts = { badge, title: el("h3", { class: "label-history-title", id: "label-flag-title" }) };
  const section = { show: (image) => showFlag(parts, image) };
  // the flag is a yes/no mark here: the text goes in the Notes tab
  parts.row = createFlagRow({
    id: "flag-note-label",
    describe: flagState,
    withNote: false,
    save: (change, failure) =>
      sendFlag(s.project.id, change, failure, (done) => onLabelFlag(s, section, done)),
  });
  parts.element = el("section", { class: "label-flag", "aria-labelledby": "label-flag-title" }, parts.title, parts.row.element);
  section.element = parts.element;
  section.focus = parts.row.focus;
  return section;
}

/**
 * Show the Info tab and put the focus in the flag section.
 * @param {Object} s - the state of the screen (`tabs` and `flag`, the section).
 */
export function openFlag(s) {
  s.tabs.show("info");
  s.flag.focus();
}

/**
 * The Flag shortcut of a Label screen: Shift + M shows the Info tab and puts the focus on the note box (Enter then
 * flags), or on Unflag when the image is flagged. Plain M keeps its meaning (where the defect is, the polygon mode).
 * @param {Object} s - the state of the screen (`tabs`, `queue` and `flag`, the section).
 * @returns {Object} the shortcut, for `registerScopedHotkeys`.
 */
export function flagKey(s) {
  return {
    ...keyMatch("label.flag", () => s.queue.current() !== null),
    description: () => t("ui.label.keys.flag"),
    handler: () => openFlag(s),
  };
}
