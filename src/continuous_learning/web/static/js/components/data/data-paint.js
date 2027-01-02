/**
 * What the Data page writes on screen from its state: the count, the tabs and which blocks are visible, the
 * selection bar, the header sentence, the empty list and the type hint.
 * @module components/data/data-paint
 */

import { formatList, formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { labelableImages, progressSentence } from "../../shell/progress.js";
import { writeSetting } from "../../shell/store.js";
import { SHAPE_TYPES, isObjectType } from "../../shell/types.js";
import { idsEmptyText } from "../ids-chip.js";
import { marksChosen } from "../image-flags.js";
import { canPromote } from "../reference-promote.js";
import { canReserve } from "../reserve-dialog.js";
import { emptyList } from "../review/review-empty.js";
import { wordsFor } from "../shapes/shape-words.js";
import { paintActiveFilters } from "./data-chips.js";
import { clearMarks } from "./data-flags.js";
import { applyReview, openLearn, showAllClasses } from "./data-review.js";
import { setIds } from "./data-scope.js";
import { paintSort } from "./data-sort.js";
import { paintSuggestionAnswers } from "./data-suggestions.js";
import { FILTER_SEGMENTS, PHONE, routeWithScope, routeWithTab, tabKey } from "./data-state.js";
import { clearTags } from "./data-tags.js";
import { paintKeepOneIn } from "./data-video-thin.js";
import { paintViews } from "./data-views.js";

/**
 * Take what the grid reports (the counts and the selection) and write the page again.
 * @param {Object} s - the state of the page.
 * @param {Object} next - the state of the grid.
 */
export function onGridChange(s, next) {
  s.info = next;
  paint(s);
}

/**
 * Keep the open tab and the task or job shown in the address, so a link or a reload opens the same view (replaced,
 * not a step of the history).
 * Nothing is written once the person has left the page.
 * @param {Object} s - the state of the page.
 */
function placeTab(s) {
  const hash = window.location.hash;
  if (s.signal.aborted || hash.split("?")[0] !== `#/p/${s.project.id}/data`) {
    return;
  }
  writeSetting(tabKey(s.project.id), s.tab);  // a reload without `?tab=` opens the tab in use, not an older one
  const wanted = routeWithScope(routeWithTab(hash, s.tab), s.scope);
  if (wanted !== hash) {
    window.history.replaceState(null, "", wanted);
  }
}

/**
 * Count the filters of the panel behind the Filters button that narrow the list (the task or job, the classes, the
 * images kept to measure, the tags, the flags and checks, and on a phone the segment) and write the count on the
 * button.
 * @param {Object} s - the state of the page.
 */
function paintFiltersCount(s) {
  const segment = FILTER_SEGMENTS.has(s.filter.kind) && window.matchMedia(PHONE).matches;
  const groups = [segment, s.scope.task !== null, (s.filter.classIds ?? []).length > 0, s.filter.kind === "reference", s.tags.names.length > 0, marksChosen(s.marks)];
  const active = groups.filter(Boolean).length;
  const badge = s.q("#filters-count");
  badge.hidden = active === 0;
  badge.textContent = active > 0 ? formatNumber(active) : "";
  badge.setAttribute("aria-label", active > 0 ? t("ui.data.filters_active", { count: active }) : "");
}

/**
 * Put the part of Curation and Map in the panel of the open tab and show it as the checks or as the map: both tabs
 * share it, so the selection made on one is the selection of the other.
 * @param {Object} s - the state of the page.
 */
function showCuration(s) {
  if (!s.curation) {
    return;
  }
  const map = s.tab === "map";
  const host = s.q(map ? "#data-map" : "#data-curation");
  if (s.curation.element.parentElement !== host) {
    host.append(s.curation.element);
  }
  s.curation.show(!host.hidden, map ? "map" : "checks");
}

/**
 * Write the texts that depend on the state: the count, the selection bar and which blocks are visible.
 * @param {Object} s - the state of the page.
 */
export function paint(s) {
  const q = s.q;
  const { total, loading, failed } = s.info;
  s.settled = s.settled || !loading;
  const searching = s.nameText !== "";
  const tagged = s.tags.names.length > 0 || marksChosen(s.marks);
  const narrowed = s.filter.kind !== "all" || s.scope.task !== null || searching || s.ids.length > 0 || s.region !== "" || tagged;
  s.referenceBar?.setActive(s.filter.kind === "reference");
  s.referenceBar?.setReviewing(s.filter.kind === "review" || s.filter.kind === "level");
  paintFiltersCount(s);
  paintActiveFilters(s);
  paintSort(s);
  if (!narrowed && !loading) {
    s.projectImages = total;
  } else if (s.projectImages === 0 && s.tasksKnown) {
    s.projectImages = s.tasks.reduce((sum, task) => sum + task.images, 0);  // the page opened already filtered
  }
  const bare = total === 0 && !narrowed && !failed && !loading;  // nothing to list (yet): no library, no filters (the toolbar stays while a list is read again)
  const empty = s.settled && bare && s.session === null && !loading;
  q("#data-loading").hidden = s.settled;
  q("#data-empty").hidden = !empty;
  q("#data-tabs").hidden = !s.settled || bare;
  q("#data-library").hidden = !s.settled || bare || s.tab !== "images";
  q("#data-tasks").hidden = !s.settled || bare || s.tab !== "tasks";
  q("#data-curation").hidden = !s.settled || bare || s.tab !== "curation";
  q("#data-map").hidden = !s.settled || bare || s.tab !== "map";
  showCuration(s);
  q("#data-actions").hidden = !s.settled || empty;
  placeTab(s);
  for (const button of s.root.querySelectorAll("[data-tab]")) {
    const chosen = button.dataset.tab === s.tab;
    button.setAttribute("aria-selected", String(chosen));
    button.tabIndex = chosen ? 0 : -1;
  }
  const importing = s.session !== null;  // the task and the labels are registered when the import ends: no lagging numbers
  q("#data-tab-tasks-count").textContent = importing || !s.tasksKnown ? "" : formatNumber(s.tasks.length);  // no "0" before the tasks are read
  q("#data-tab-images-count").textContent = importing ? "" : formatNumber(narrowed && !loading ? total : s.projectImages);  // a filter counts what the grid shows
  q("#library-nomatch").hidden = !(total === 0 && narrowed && !loading);
  if (!q("#library-nomatch").hidden) {
    paintNoMatch(s);
  }
  q("#library-count").textContent = loading && total === 0 ? "" : t("ui.data.count", { count: total });  // no "No images" while the first page is on its way
  if (!loading) {
    s.filters?.announce(total);
  }
  paintSelection(s);
  paintContext(s, importing, narrowed && !loading ? total : null);
  q("#drop-project").textContent = t("ui.data.drop.project", { name: s.project.name });
  paintTypeHint(s);
  paintViews(s);
}

/**
 * Tell whether every image shown is selected (Select all shown then reads Clear selection).
 * @param {Object} s - the state of the page.
 * @returns {boolean} true when at least one image is shown and all of them are selected.
 */
export function allShownSelected(s) {
  const { loaded, selected } = s.info;
  return loaded > 0 && selected >= loaded;
}

/**
 * Tell whether the button selects every image of the list: a long list is read a page at a time, so its button
 * names the count of the list and takes the pages not read yet too.
 * @param {Object} s - the state of the page.
 * @returns {boolean} true when "Select all N" takes more than the images read.
 */
function canSelectMatching(s) {
  return s.info.hasMore && s.info.selected < s.info.total;
}

/**
 * Write the text of the select-all button.
 * @param {Object} s - the state of the page.
 * @param {boolean} matching - true when it selects the whole list.
 * @param {boolean} clearing - true when it clears the selection.
 * @returns {string} the translated text.
 */
function selectAllText(s, matching, clearing) {
  if (clearing) {
    return t("ui.data.selection.clear");
  }
  return t("ui.data.selection.select_all", { count: formatNumber(matching ? s.info.total : s.info.loaded) });
}

/**
 * Write the selection bar: the count and which of its buttons show.
 * @param {Object} s - the state of the page.
 */
function paintSelection(s) {
  const q = s.q;
  const { loaded, selected } = s.info;
  const selectAll = q("#select-all");
  const matching = canSelectMatching(s);
  const clearing = allShownSelected(s) && !matching;  // the same button then clears, so it never jumps or vanishes
  if (!clearing) {
    selectAll.style.minWidth = "";
  } else if (selectAll.dataset.mode !== "clear") {
    selectAll.style.minWidth = `${selectAll.offsetWidth}px`;  // the size it had as "Select all": it does not move
  }
  selectAll.dataset.mode = clearing ? "clear" : matching ? "matching" : "shown";
  selectAll.textContent = selectAllText(s, matching, clearing);
  selectAll.title = clearing ? "" : t("ui.data.select_hint");
  selectAll.disabled = loaded === 0;
  q("#selection-count").textContent = selected > 0 ? t("ui.data.selection.count", { count: selected }) : "";
  q("#selection-bar").hidden = selected === 0;
  q("#selection-view").hidden = selected !== 1;
  q("#selection-open").hidden = selected !== 1;
  q("#selection-clear").hidden = selected === 0 || clearing;  // one Clear at a time: the top button when all is selected
  q("#selection-remove").hidden = selected === 0;
  q("#selection-label").hidden = selected === 0 || isObjectType(s.project.type);  // boxes and regions are labelled in Label, with no class for the whole image
  paintSuggestionAnswers(s);
  paintReferenceButtons(s);
  paintKeepOneIn(s);
}

/**
 * Write the two buttons of the reference images: how many of the selected images each one reaches. Pages not read
 * yet (after "Select all") are not known, so the button then names no number and shows, unless no task of the
 * project keeps an image to measure (then no image can be used as an example).
 * @param {Object} s - the state of the page.
 */
function paintReferenceButtons(s) {
  const read = s.grid.selectedImages();
  const unread = s.info.selected > read.length;
  const promotable = read.filter(canPromote).length;
  const reservable = read.filter(canReserve).length;
  const noReference = s.tasksKnown && s.tasks.every((task) => !task.references);
  const { q } = s;
  q("#selection-reserve").hidden = !unread && reservable === 0;
  q("#selection-reserve-text").textContent = unread ? t("ui.reference.reserve.selection_any") : t("ui.reference.reserve.selection", { count: reservable, images: formatNumber(reservable) });
  q("#selection-reserve").title = unread ? "" : t("ui.reference.reserve.selection_hint");
  q("#selection-promote").title = unread ? "" : t("ui.reference.promote.button_hint");
  q("#selection-promote").hidden = noReference || (!unread && promotable === 0);
  q("#selection-promote-text").textContent = unread ? t("ui.reference.promote.button_any") : t("ui.reference.promote.button", { count: promotable, images: formatNumber(promotable) });
}

/**
 * Write the sentence under the title: the images, the tasks and how far the labelling is.
 * @param {Object} s - the state of the page.
 * @param {boolean} importing - true while an import runs (no number then).
 * @param {number|null} shown - the images the filters leave in the list, or null when nothing narrows it.
 */
function paintContext(s, importing, shown) {
  const labeledTotal = s.tasks.reduce((sum, task) => sum + task.labeled, 0);
  const references = s.tasks.reduce((sum, task) => sum + (task.references ?? 0), 0);
  const ready = !importing && s.settled && s.tasksKnown;
  const project = s.q("#data-project");
  project.title = ready && references > 0 ? t("ui.labeled.report.reference_hint") : "";
  if (!ready || s.projectImages === 0) {  // an empty project: the empty state below says it, with no line of zeros
    project.textContent = importing ? t("ui.data.context.importing") : "";
    return;
  }
  const images = shown === null
    ? t("ui.data.count.images", { count: s.projectImages, number: formatNumber(s.projectImages) })
    : t("ui.data.count.images_shown", { count: s.projectImages, number: formatNumber(s.projectImages), shown: formatNumber(shown) });
  const tasks = t("ui.data.count.tasks", { count: s.tasks.length, number: formatNumber(s.tasks.length) });
  if (shown !== null || s.tasksStale) {
    project.textContent = `${images} · ${tasks}`;  // the labeled count is the whole project's: it does not sit next to a filtered count, nor next to old task counts
    return;
  }
  const labelable = labelableImages(s.projectImages, references);
  if (references === 0) {
    project.textContent = t("ui.data.context", { images, tasks, progress: progressSentence(labeledTotal, labelable) });
    return;
  }
  // the images to teach and the images kept to measure, each named, so the two numbers add up to the images
  const kept = t("ui.data.count.references", { number: formatNumber(references) });
  const teach = labelable > 0 ? `${progressSentence(labeledTotal, labelable, "ui.label.progress.rest")} · ` : "";
  project.textContent = t("ui.data.context", { images, tasks, progress: `${teach}${kept}` });
}

/**
 * Say which annotation type the import and export of this page are for, when the project has more than one:
 * they follow the type chosen in the switcher at the top.
 * @param {Object} s - the state of the page.
 */
function paintTypeHint(s) {
  const hint = s.q("#data-type-hint");
  const others = (s.project.typeList ?? []).filter((item) => item.id !== s.project.type);
  hint.hidden = others.length === 0;
  if (others.length > 0) {
    hint.textContent = t("ui.data.type_hint", { type: t(`ui.type.${s.project.type}.chip`), others: formatList(others.map((item) => t(`ui.type.${item.id}.chip`)), "disjunction") });
  }
}

/**
 * Clear the file name search and put the focus back in its box.
 * @param {Object} s - the state of the page.
 */
function clearSearch(s) {
  s.imageSearch.clear();
  s.q("#data-search-input").focus();
}

/**
 * Do what the button of an empty list says: learn, show all classes or go to the segment that has images.
 * @param {Object} s - the state of the page.
 * @param {{next: Object|null}} empty - the answer of `emptyList`.
 */
function followEmpty(s, empty) {
  if (empty.next === null) {
    openLearn(s);
    return;
  }
  if (empty.next.classes) {
    showAllClasses(s);
    return;
  }
  s.reviewFilter.set(empty.next);
  applyReview(s, s.reviewFilter.state());
}

/**
 * Say why the grid is empty, with the one button that helps (the sentence and the button come from `emptyList`).
 * @param {Object} s - the state of the page.
 */
function paintNoMatch(s) {
  const q = s.q;
  if (s.nameText !== "") {  // a name that nothing has: the one way out is to clear it
    q("#library-nomatch-text").textContent = t("ui.data.search_empty", { query: s.nameText });
    const clear = q("#library-nomatch-action");
    clear.textContent = t("ui.data.search_clear");
    clear.onclick = () => clearSearch(s);
    return;
  }
  if (s.ids.length > 0) {  // the images of a link are not in this list: the way out is to clear that filter
    q("#library-nomatch-text").textContent = idsEmptyText(s.idsText);
    const clear = q("#library-nomatch-action");
    clear.textContent = t("ui.data.ids.clear");
    clear.onclick = () => setIds(s, []);
    return;
  }
  if (s.tags.names.length > 0) {  // no image has these tags (with the other filters): the way out is to clear them
    q("#library-nomatch-text").textContent = t("ui.tags.nomatch", { names: formatList(s.tags.names, s.tags.mode === "all" ? "conjunction" : "disjunction") });
    const clear = q("#library-nomatch-action");
    clear.textContent = t("ui.tags.nomatch_clear");
    clear.onclick = () => clearTags(s);
    return;
  }
  if (marksChosen(s.marks)) {  // no image is flagged or checked (with the other filters): the way out is to clear that filter
    q("#library-nomatch-text").textContent = t(s.marks.issues ? "ui.checks.nomatch" : "ui.flags.nomatch");
    const clear = q("#library-nomatch-action");
    clear.textContent = t(s.marks.issues ? "ui.checks.nomatch_clear" : "ui.flags.nomatch_clear");
    clear.onclick = () => clearMarks(s);
    return;
  }
  const { filter, review } = s;
  const classNames = (filter.classIds ?? []).map((id) => s.classes.find((item) => item.id === id)?.name).filter(Boolean);
  const empty = emptyList({ kind: filter.kind, hasModel: s.currentModel !== null, level: filter.level ?? null, includeHeld: Boolean(filter.includeReference), review, waiting: (review?.to_label ?? 0) + (review?.to_review ?? 0), classNames, status: filter.status?.[0] ?? null, words: wordsFor(SHAPE_TYPES.has(s.project.type)) });
  q("#library-nomatch-text").textContent = empty.text;
  const button = q("#library-nomatch-action");
  button.textContent = empty.label;
  button.onclick = () => followEmpty(s, empty);
}

/**
 * Disable or enable the import buttons while an import runs (the line under the title says why, and the progress
 * card has its Cancel).
 * @param {Object} s - the state of the page.
 * @param {boolean} busy - true while an import runs.
 */
export function setBusy(s, busy) {
  for (const button of [...s.importButtons, ...s.root.querySelectorAll("[data-add-menu] .menu > button, [data-import-menu] .menu > button")]) {
    button.disabled = busy;
  }
}
