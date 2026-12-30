/**
 * The group cards of Curation (leaks, duplicates and similar images): a few thumbnails with their role, and the
 * buttons that select the group, or hide or move to the trash all but the image that stays. The app suggests the
 * image that stays; a click on another thumbnail of a group of copies makes it the one that stays.
 * @module components/curation/curation-groups
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { formatDecimal } from "../../shell/format.js";
import { suggestionChip } from "../provenance-chip.js";
import { embedNote } from "./curation-embed.js";
import { roleLabel, roleRank } from "./curation-text.js";
import { readFindings } from "./curation-api.js";

const SHOWN = 6;  // thumbnails on a card

/**
 * Give the image a group keeps when the others are hidden or trashed: the one chosen on the card while it is
 * still active, else the suggestion: an active taught image first, then one kept to measure, then one in
 * progress, then an unlabeled one (in list order within a role).
 * @param {Array<{id: string, role: string, image_state: string}>} images - the images of a group.
 * @param {string} [chosen] - the image chosen on the card, if any.
 * @returns {string|null} the id kept, or null when no image of the group is active.
 */
function keptImage(images, chosen) {
  const active = images.filter((image) => image.image_state === "active");
  if (active.some((image) => image.id === chosen)) {
    return chosen;
  }
  const ranked = [...active].sort((a, b) => roleRank(a.role) - roleRank(b.role));
  return ranked[0]?.id ?? null;
}

/**
 * Draw one thumbnail with its role chip (the suggestion chip of Data for an unlabeled image the model has a
 * suggestion for) and, on the image a group keeps, the mark "kept". In a group of copies, the picture of an active
 * image is a toggle that makes it the image that stays.
 * @param {{id: string, name: string, role: string, image_state: string, suggestion?: Object|null}} image - the image
 *   of a group.
 * @param {boolean} kept - whether it is the image kept when the others are hidden or trashed.
 * @param {Function|null} onKeep - called when its picture is pressed, or null when it cannot be chosen.
 * @param {Object} look - how to say a suggestion: `classes` (the classes of the type) and `anomaly`.
 * @returns {HTMLElement} the figure.
 */
function thumbnail(image, kept, onKeep, look) {
  const picture = el("img", { src: `/api/images/${image.id}/thumb`, alt: "", loading: "lazy", decoding: "async" });
  const attributes = { type: "button", class: "cur-thumb-keep", "aria-pressed": String(kept), "aria-label": t("ui.curation.keep_this", { name: image.name }), title: t("ui.curation.keep_this", { name: image.name }), onclick: onKeep };
  return el(
    "figure",
    { class: `cur-thumb${image.image_state === "excluded" ? " is-excluded" : ""}` },
    onKeep === null ? picture : el("button", attributes, picture),
    kept ? el("span", { class: "cur-chip cur-kept", text: t("ui.curation.kept") }) : null,  // on the picture: every caption keeps one line
    el("figcaption", {}, image.suggestion ? suggestionChip(look.classes.find((item) => item.id === image.suggestion.class_id) ?? null, image.suggestion.level, "is-mini", [], look.anomaly) : el("span", { class: `cur-chip cur-role-${image.role}`, text: roleLabel(image.role) })),
    el("span", { class: "cur-thumb-name", text: image.name }),
  );
}

/**
 * Give the thumbnails a card shows: the suggested image first, then the others in list order (a choice moves
 * nothing under the pointer); an image chosen beyond the first `SHOWN` takes the last place.
 * @param {Array<{id: string}>} images - the images of a group.
 * @param {string|null} suggested - the id the app suggests to keep.
 * @param {string|null} kept - the id kept.
 * @returns {Array<Object>} at most `SHOWN` images.
 */
function shownImages(images, suggested, kept) {
  const first = images.filter((image) => image.id === suggested);
  const shown = [...first, ...images.filter((image) => image.id !== suggested)].slice(0, SHOWN);
  const chosen = images.find((image) => image.id === kept);
  if (chosen && !shown.includes(chosen)) {
    shown[SHOWN - 1] = chosen;
  }
  return shown;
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
 * @param {number} groups - the groups in scope.
 * @param {number} images - their images.
 * @returns {string} for example "233 groups, 755 images".
 */
export function groupsTotal(groups, images) {
  return t("ui.curation.groups_total", { groups, images });
}

/**
 * Draw the buttons of a group card: select the group and, for copies, hide or trash every image but the one kept.
 * @param {string[]} ids - the images of the group.
 * @param {string[]} rest - its active images other than the one kept.
 * @param {boolean} copies - whether the group holds copies (not only similar images).
 * @param {Object} act - the actions: `select(ids)`, `excludeRest(ids)` and `trashRest(ids)`.
 * @returns {HTMLElement} the row of buttons.
 */
function groupActions(ids, rest, copies, act) {
  const button = (text, onclick, title = null) => el("button", { type: "button", class: "btn btn-secondary btn-sm", text, title, disabled: rest.length === 0, onclick });
  const select = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.select_group"), onclick: () => act.select(ids) });
  if (!copies) {
    return el("div", { class: "cur-group-actions" }, select);
  }
  const hide = button(t("ui.curation.exclude_rest"), () => act.excludeRest(rest), t("ui.curation.exclude_rest_hint"));
  const trash = button(t("ui.curation.trash_rest"), () => act.trashRest(rest), t("ui.curation.trash_rest_hint"));
  return el("div", { class: "cur-group-actions" }, select, hide, trash);
}

/**
 * Draw one group card.
 * @param {Object} group - a group of the findings (`id`, `images`).
 * @param {string} check - `leaks`, `duplicates` or `similar`.
 * @param {Map<string, string>} chosen - the image chosen to stay, by group.
 * @param {Object} act - the actions: `select(ids)`, `excludeRest(ids)`, `trashRest(ids)` and `paint()`.
 * @param {Object} look - how to say a suggestion: `classes` and `anomaly`.
 * @returns {HTMLElement} the card.
 */
function groupCard(group, check, chosen, act, look) {
  const copies = check !== "similar";
  const suggested = keptImage(group.images);
  const kept = copies ? keptImage(group.images, chosen.get(group.id)) : null;
  const ids = group.images.map((image) => image.id);
  const rest = group.images.filter((image) => image.image_state === "active" && image.id !== kept).map((image) => image.id);
  const keep = (image) => () => {
    chosen.set(group.id, image.id);
    act.paint();
  };
  const thumbs = shownImages(group.images, suggested, kept).map((image) => thumbnail(image, image.id === kept, copies && image.image_state === "active" ? keep(image) : null, look));
  return el(
    "article",
    { class: "cur-group", "data-group": group.id },
    el("p", { class: "cur-group-head", text: groupSentence(group, check) }),
    el("div", { class: "cur-thumbs" }, ...thumbs),
    group.images.length > SHOWN ? el("p", { class: "muted", text: t("ui.curation.and_more", { count: group.images.length - SHOWN }) }) : null,
    groupActions(ids, rest, copies, act),
  );
}

/**
 * Draw the cards of a check of groups, a page at a time: a marker at the end reads the next page when it scrolls
 * near.
 * @param {Object} s - the state of the tab.
 * @param {string} check - `leaks`, `duplicates` or `similar`.
 * @param {Object} act - the actions of the tab (`select`, `excludeRest`, `trashRest`, `moreGroups`, `paint`).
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
  const count = findings.counts[check];
  if (count === 0 && check === "similar") {
    return el("p", { class: "muted", text: t("ui.curation.similar_none", { threshold: formatDecimal(findings.similar_threshold) }) });
  }
  if (count === 0) {
    return el("p", { class: "muted", text: t("ui.curation.none_found") });
  }
  const listed = s.groupList?.check === check && s.groupList.findings === findings ? s.groupList : null;
  if (listed === null || listed.total === null) {
    act.moreGroups(check);  // the first page of this check, scope and answer
    return el("p", { class: "muted", text: t("ui.loading") });
  }
  const total = el("p", { class: "muted cur-groups-total", text: groupsTotal(count, findings.images[check]) });
  const hint = check === "similar" ? null : el("p", { class: "muted", text: t("ui.curation.keep_hint") });
  const look = { classes: s.classes ?? [], anomaly: s.project?.type === "anomaly" };
  const cards = el("div", { class: "cur-groups" }, ...listed.groups.map((group) => groupCard(group, check, s.keptChoice, act, look)));
  s.groupObserver?.disconnect();
  if (listed.groups.length < listed.total && !listed.failed) {
    const sentinel = el("div", { class: "cur-rows-more", "aria-hidden": "true" });
    cards.append(sentinel);
    s.groupObserver = new IntersectionObserver((entries) => entries.some((entry) => entry.isIntersecting) && act.moreGroups(check), { rootMargin: "400px" });
    s.groupObserver.observe(sentinel);
  }
  return el("div", { class: "cur-groups-list" }, total, hint, cards);
}

/**
 * Read the next page of the groups of a check (the first one for another check, scope or answer) and draw.
 * @param {Object} s - the state of the tab.
 * @param {string} check - `leaks`, `duplicates` or `similar`.
 * @param {Function} paint - draws the panel again.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function moreGroups(s, check, paint) {
  const findings = s.parts.findings;
  const fresh = s.groupList?.check === check && s.groupList.findings === findings ? s.groupList : null;
  const list = fresh ?? { check, findings, groups: [], total: null, failed: false, loading: false };
  if (list.loading || list.failed || (list.total !== null && list.groups.length >= list.total)) {
    return;
  }
  list.loading = true;
  s.groupList = list;
  const answer = await readFindings(s.project.id, s.project.type, s.task, check, list.groups.length);
  list.loading = false;
  if (s.groupList !== list || s.parts.findings !== findings) {
    return;  // another check, scope or answer meanwhile: its own reading draws
  }
  if (answer === null) {
    list.failed = true;
    list.total = list.groups.length;
  } else {
    list.groups.push(...answer.groups);
    list.total = answer.groups_total;
  }
  paint();
}

/**
 * Read the counts of the groups of the scope again (it changed) and draw; an answer for a scope left meanwhile is
 * dropped.
 * @param {Object} s - the state of the tab.
 * @param {Function} paint - draws the tiles and the panel of the active check.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function reloadFindings(s, paint) {
  const { task } = s;
  const findings = await readFindings(s.project.id, s.project.type, task);
  if (task !== s.task) {
    return;  // the scope changed meanwhile: its own reading draws
  }
  s.parts = { ...s.parts, findings };
  paint();
}
