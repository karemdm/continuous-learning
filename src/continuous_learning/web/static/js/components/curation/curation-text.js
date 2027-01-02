/**
 * The texts of Curation that depend on a name (a check, a role, a reason). Each key is written out in full, so the
 * test that looks for unused texts and the translators can find it.
 * @module components/curation/curation-text
 */

import { t } from "../../shell/i18n.js";

/**
 * Give the label of a check (a tile).
 * @param {string} check - `leaks`, `duplicates`, `similar`, `mislabels`, `unusable`, `odd`, `exposure`, `blurry`, `picks` or `excluded`.
 * @returns {string} the translated label.
 */
export function checkLabel(check) {
  const labels = {
    leaks: t("ui.curation.check.leaks"),
    duplicates: t("ui.curation.check.duplicates"),
    similar: t("ui.curation.check.similar"),
    mislabels: t("ui.curation.check.mislabels"),
    unusable: t("ui.curation.check.unusable"),
    odd: t("ui.curation.check.odd"),
    exposure: t("ui.curation.check.exposure"),
    blurry: t("ui.curation.check.blurry"),
    picks: t("ui.curation.check.picks"),
    excluded: t("ui.curation.check.excluded"),
  };
  return labels[check];
}

/**
 * Give the short line under the label of a tile: what the check finds, in plain words.
 * @param {string} check - the check.
 * @returns {string} the translated line.
 */
export function checkFind(check) {
  const find = {
    leaks: t("ui.curation.find.leaks"),
    duplicates: t("ui.curation.find.duplicates"),
    similar: t("ui.curation.find.similar"),
    mislabels: t("ui.curation.find.mislabels"),
    unusable: t("ui.curation.find.unusable"),
    odd: t("ui.curation.find.odd"),
    exposure: t("ui.curation.find.exposure"),
    blurry: t("ui.curation.find.blurry"),
    picks: t("ui.curation.find.picks"),
    excluded: t("ui.curation.find.excluded"),
  };
  return find[check];
}

/**
 * Give the one-sentence help of a check, shown at the top of its panel.
 * @param {string} check - the check.
 * @returns {string} the translated help.
 */
export function checkHelp(check) {
  const help = {
    leaks: t("ui.curation.help.leaks"),
    duplicates: t("ui.curation.help.duplicates"),
    similar: t("ui.curation.help.similar"),
    mislabels: t("ui.curation.help.mislabels"),
    unusable: t("ui.curation.help.unusable"),
    odd: t("ui.curation.help.odd"),
    exposure: t("ui.curation.help.exposure"),
    blurry: t("ui.curation.help.blurry"),
    picks: t("ui.curation.help.picks"),
    excluded: t("ui.curation.help.excluded"),
  };
  return help[check];
}

/**
 * Give the detail that follows the help of a check, kept behind a toggle so the panel opens on one sentence.
 * @param {string} check - the check.
 * @returns {string|null} the translated detail, or null when the help says it all.
 */
export function checkMore(check) {
  const more = {
    duplicates: t("ui.curation.more.duplicates"),
    similar: t("ui.curation.more.similar"),
    mislabels: t("ui.curation.more.mislabels"),
    odd: t("ui.curation.more.odd"),
    exposure: t("ui.curation.more.exposure"),
    blurry: t("ui.curation.more.blurry"),
    picks: t("ui.curation.more.picks"),
    excluded: t("ui.curation.more.excluded"),
  };
  return more[check] ?? null;
}

/** The roles of an image, in the order a group of copies prefers to keep them: a taught one first. */
export const ROLE_ORDER = ["taught", "measure", "in_progress", "unlabeled"];

/**
 * Give the rank of a role in `ROLE_ORDER` (an unknown role last).
 * @param {string} role - the role of an image.
 * @returns {number} its rank.
 */
export function roleRank(role) {
  const rank = ROLE_ORDER.indexOf(role);
  return rank === -1 ? ROLE_ORDER.length : rank;
}

/**
 * Give the label of the role of an image.
 * @param {string} role - `taught`, `measure`, `in_progress` or `unlabeled`.
 * @returns {string} the translated label.
 */
export function roleLabel(role) {
  const labels = {
    taught: t("ui.curation.role.taught"),
    measure: t("ui.curation.role.measure"),
    in_progress: t("ui.curation.role.in_progress"),
    unlabeled: t("ui.curation.role.unlabeled"),
  };
  return labels[role];
}

/**
 * Give the label of a reason to exclude images.
 * @param {string} reason - `duplicate`, `blurry`, `unusable`, `off_topic` or `other`.
 * @returns {string} the translated label.
 */
export function reasonLabel(reason) {
  const labels = {
    duplicate: t("ui.curation.reason.duplicate"),
    blurry: t("ui.curation.reason.blurry"),
    unusable: t("ui.curation.reason.unusable"),
    off_topic: t("ui.curation.reason.off_topic"),
    other: t("ui.curation.reason.other"),
  };
  return labels[reason];
}

/**
 * Give the label of a health measure shown on an image.
 * @param {string} name - `sharpness`, `brightness`, `contrast` or `aspect`.
 * @returns {string} the translated label.
 */
export function measureLabel(name) {
  const labels = {
    sharpness: t("ui.curation.measure.sharpness"),
    brightness: t("ui.curation.measure.brightness"),
    contrast: t("ui.curation.measure.contrast"),
    aspect: t("ui.curation.measure.aspect"),
  };
  return labels[name];
}
