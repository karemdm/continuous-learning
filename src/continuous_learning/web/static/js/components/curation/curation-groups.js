/**
 * The group cards of Curation (leaks, duplicates and similar images): a few thumbnails with their role, and the
 * buttons that select the group or exclude all but one image of it.
 * @module components/curation/curation-groups
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { formatDecimal } from "../../shell/format.js";
import { embedNote } from "./curation-embed.js";
import { roleLabel } from "./curation-text.js";
import { groupsInScope } from "./curation-state.js";

const SHOWN = 6;  // thumbnails on a card
const KEEP_ORDER = { taught: 0, measure: 1, unlabeled: 2 };  // the image kept: a taught one first

/**
 * Choose the image a group keeps when the others are excluded: an active taught image first, then one kept to
 * measure, then an unlabeled one (in list order within a role).
 * @param {Array<{id: string, role: string, image_state: string}>} images - the images of a group.
 * @returns {string|null} the id kept, or null when no image of the group is active.
 */
function keptImage(images) {
  const active = images.filter((image) => image.image_state === "active");
  const ranked = [...active].sort((a, b) => (KEEP_ORDER[a.role] ?? 3) - (KEEP_ORDER[b.role] ?? 3));
  return ranked[0]?.id ?? null;
}

/**
 * Draw one thumbnail with its role chip and, on the image a group keeps, the mark "kept".
 * @param {{id: string, name: string, role: string, image_state: string}} image - the image of a group.
 * @param {boolean} kept - whether it is the image kept when the others are excluded.
 * @returns {HTMLElement} the figure.
 */
function thumbnail(image, kept) {
  return el(
    "figure",
    { class: `cur-thumb${image.image_state === "excluded" ? " is-excluded" : ""}` },
    el("img", { src: `/api/images/${image.id}/thumb`, alt: "", loading: "lazy", decoding: "async" }),
    kept ? el("span", { class: "cur-chip cur-kept", text: t("ui.curation.kept") }) : null,  // on the picture: every caption keeps one line
    el("figcaption", {}, el("span", { class: `cur-chip cur-role-${image.role}`, text: roleLabel(image.role) })),
    el("span", { class: "cur-thumb-name", text: image.name }),
  );
}

/**
 * Give the thumbnails a card shows: the kept image first, then the others in list order.
 * @param {Array<{id: string}>} images - the images of a group.
 * @param {string|null} kept - the id kept.
 * @returns {Array<Object>} at most `SHOWN` images.
 */
function shownImages(images, kept) {
  const first = images.filter((image) => image.id === kept);
  return [...first, ...images.filter((image) => image.id !== kept)].slice(0, SHOWN);
}

/**
 * Give the head line of a group card: who leaks, how many near-copies, or how many look alike.
 * @param {Object} group - a group of the findings (`images`, and `taught` and `measure` for a leak).
 * @param {string} check - `leaks`, `duplicates` or `similar`.
 * @returns {string} the translated line.
 */
function groupSentence(group, check) {
  const count = group.images.length;
  if (check === "leaks") {
    return t("ui.curation.leak_sentence", { taught: group.taught.length, measure: group.measure.length });
  }
  return t(check === "duplicates" ? "ui.curation.duplicate_size" : "ui.curation.group_size", { count });
}

/**
 * Give how many groups and images a check of groups holds, in words.
 * @param {Array<{images: Array}>} groups - the groups in scope.
 * @returns {string} for example "233 groups, 755 images".
 */
export function groupsTotal(groups) {
  const images = groups.reduce((sum, group) => sum + group.images.length, 0);
  return t("ui.curation.groups_total", { groups: groups.length, images });
}

/**
 * Draw one group card.
 * @param {Object} group - a group of the findings (`id`, `images`).
 * @param {string} check - `leaks`, `duplicates` or `similar`.
 * @param {Object} act - the actions: `select(ids)` and `excludeRest(ids)`.
 * @returns {HTMLElement} the card.
 */
function groupCard(group, check, act) {
  const active = group.images.filter((image) => image.image_state === "active");
  const kept = keptImage(group.images);
  const ids = group.images.map((image) => image.id);
  const sentence = groupSentence(group, check);
  return el(
    "article",
    { class: "cur-group", "data-group": group.id },
    el("p", { class: "cur-group-head", text: sentence }),
    el("div", { class: "cur-thumbs" }, ...shownImages(group.images, kept).map((image) => thumbnail(image, image.id === kept))),
    group.images.length > SHOWN ? el("p", { class: "muted", text: t("ui.curation.and_more", { count: group.images.length - SHOWN }) }) : null,
    el(
      "div",
      { class: "cur-group-actions" },
      el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.select_group"), onclick: () => act.select(ids) }),
      check === "similar" ? null : el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.exclude_rest"), title: t("ui.curation.exclude_rest_hint"), disabled: active.length < 2, onclick: () => act.excludeRest(active.filter((image) => image.id !== kept).map((image) => image.id)) }),
    ),
  );
}

/**
 * Draw the cards of a check of groups.
 * @param {Object} s - the state of the tab.
 * @param {string} check - `leaks`, `duplicates` or `similar`.
 * @param {Object} act - the actions of the tab.
 * @returns {HTMLElement} the list, or a sentence when there is nothing.
 */
export function drawGroups(s, check, act) {
  const { findings } = s.parts;
  if (findings === null || !findings.ready) {
    return findings === null ? el("p", { class: "muted", text: t("ui.curation.unavailable") }) : embedNote();
  }
  if (check === "similar" && !findings.similar_ready) {
    return el("p", { class: "muted", text: t("ui.curation.similar_not_ready") });
  }
  const groups = groupsInScope(findings[check], s.task);
  if (groups.length === 0 && check === "similar") {
    return el("p", { class: "muted", text: t("ui.curation.similar_none", { threshold: formatDecimal(findings.similar_threshold) }) });
  }
  if (groups.length === 0) {
    return el("p", { class: "muted", text: t("ui.curation.none_found") });
  }
  const total = el("p", { class: "muted cur-groups-total", text: groupsTotal(groups) });
  const cards = groups.map((group) => groupCard(group, check, act));
  return el("div", { class: "cur-groups-list" }, total, el("div", { class: "cur-groups" }, ...cards));
}
