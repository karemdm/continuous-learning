/**
 * What a person can do with a saved region: save a draft or a selection as one, rename, recolour, reshape, redraw
 * on the new layout, make a tag of it, delete it (with an undo). Every call that changes the server reads the
 * regions again through `done`.
 * @module components/curation/regions-actions
 */

import { ApiError, attempt, errorText } from "../../shell/api.js";
import { confirmOnEnter, openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { TAG_MAX, addTag, listTags, sameTag } from "../image-tags.js";
import { changeRegion, deleteRegion, restoreRegion, saveRegion } from "./map-api.js";
import { pointsInside } from "./map-geometry.js";
import { readPalette } from "./map-render.js";
import { hullShape, shapeOfEditing } from "./regions-edit.js";

const UNDO_MS = 8000;

/**
 * Give the name a new region takes when the person gives none, in the language of the screen.
 * @param {Object} s - the state of the tab (`regionNext`, the number the server gives the next region).
 * @returns {string} for example "Region 3".
 */
export function defaultRegionName(s) {
  return t("ui.curation.region.default_name", { number: s.regionNext });
}

/**
 * Give the colour a new region takes: the class colours in turn, so regions drawn one after the other differ.
 * @param {Object} s - the state of the tab (`regionNext`, the number the server gives the next region).
 * @returns {string|null} a `#rrggbb` colour, or null (the server default) when the tokens cannot be read.
 */
export function defaultRegionColor(s) {
  const colors = readPalette().classes.filter((color) => /^#[0-9a-f]{6}$/i.test(color));
  return colors.length === 0 ? null : colors[(s.regionNext - 1) % colors.length].toLowerCase();
}

/**
 * Save the draft the person drew as a region.
 * @param {Object} s - the state of the tab.
 * @param {string} name - the name (empty for the default name in the language of the screen).
 * @param {Function} done - read the regions again.
 * @returns {Promise<void>} resolves when saved.
 */
export async function saveDraft(s, name, done) {
  const m = s.map.m;
  const draft = m.draft;
  const shape = draft.kind === "box" ? { kind: "box", points: draft.points } : { kind: "lasso", points: draft.points };
  const body = { ids: s.draftIds, name: name.trim() || defaultRegionName(s), color: defaultRegionColor(s), shape, layout: m.data.layout, task: s.task, type: s.project.type };
  const region = await attempt(() => saveRegion(s.project.id, body));
  if (region !== null) {
    showToast(t("ui.curation.region.saved", { name: region.name }), { kind: "ok" });
    s.map.clearDraft();
    done();
  }
}

/**
 * Save the images selected now (a finding, a cluster, picks) as a region with no drawn outline.
 * @param {Object} s - the state of the tab.
 * @param {Function} done - read the regions again.
 * @param {string[]} [ids] - the images, when only a part of the selection is saved.
 * @returns {Promise<Object|null>} the region, or null when it could not be saved (the message is shown).
 */
export async function saveSelection(s, done, ids = s.ids) {
  const body = { ids, name: defaultRegionName(s), color: defaultRegionColor(s), layout: s.map.m.data?.layout ?? null, task: s.task, type: s.project.type };
  const region = await attempt(() => saveRegion(s.project.id, body));
  if (region !== null) {
    showToast(t("ui.curation.region.saved", { name: region.name }), { kind: "ok" });
    done();
  }
  return region;
}

/**
 * Ask for a new name and rename a region.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {Function} done - read the regions again.
 */
export function renameRegion(s, region, done) {
  const input = el("input", { type: "text", class: "input", value: region.name, maxlength: "60", "aria-label": t("ui.curation.region.name") });
  const failure = el("p", { class: "field-error", role: "alert" });
  input.addEventListener("keydown", confirmOnEnter);
  openDialog({
    title: t("ui.curation.region.rename_title"),
    body: el("div", { class: "form" }, el("label", {}, el("span", { text: t("ui.curation.region.name") }), input), failure),
    initialFocus: "input",
    actions: [{ label: t("ui.curation.region.rename"), kind: "primary", onClick: () => applyName(s, region, input, failure, done) }],
  });
}

/**
 * Send the new name.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {HTMLInputElement} input - the name field.
 * @param {HTMLElement} failure - where a refusal is written.
 * @param {Function} done - read the regions again.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function applyName(s, region, input, failure, done) {
  try {
    await changeRegion(s.project.id, region.id, { name: input.value });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    failure.textContent = errorText(error);
    return false;
  }
  done();
  return undefined;
}

/**
 * Change the colour of a region.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {string} color - `#rrggbb`.
 * @param {Function} done - read the regions again.
 * @returns {Promise<void>} resolves when changed.
 */
export async function recolorRegion(s, region, color, done) {
  if ((await attempt(() => changeRegion(s.project.id, region.id, { color }))) !== null) {
    done();
  }
}

/**
 * Replace the outline of a region with the hull of its images on the layout now.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {Function} done - read the regions again.
 * @returns {Promise<void>} resolves when redrawn.
 */
export async function redrawRegion(s, region, done) {
  const m = s.map.m;
  const body = { shape: hullShape(m, region.ids), layout: m.data.layout };
  if ((await attempt(() => changeRegion(s.project.id, region.id, body))) !== null) {
    showToast(t("ui.curation.region.redrawn"), { kind: "ok" });
    done();
  }
}

/**
 * Ask before applying a reshaped outline, saying how many images the region has now and after.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {Function} done - read the regions again and leave the edit mode.
 */
export function applyEdit(s, region, done) {
  const m = s.map.m;
  const inside = pointsInside(m.data.x, m.data.y, m.editing.polygon).map((index) => m.data.ids[index]);
  openDialog({
    title: t("ui.curation.region.apply_title"),
    body: el("p", { text: t("ui.curation.region.apply_body", { now: region.count, after: inside.length }) }),
    actions: [{ label: t("ui.curation.region.apply"), kind: "primary", onClick: () => commitEdit(s, region, inside, done) }],
  });
}

/**
 * Save the reshaped outline with the images it holds now.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {string[]} ids - the images inside the new outline.
 * @param {Function} done - read the regions again and leave the edit mode.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function commitEdit(s, region, ids, done) {
  const m = s.map.m;
  const body = { shape: shapeOfEditing(m.editing), ids, layout: m.data.layout };
  if ((await attempt(() => changeRegion(s.project.id, region.id, body))) === null) {
    return false;
  }
  done();
  return undefined;
}

/**
 * Delete a region and offer to undo it for a few seconds.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {Function} done - read the regions again.
 * @returns {Promise<void>} resolves when deleted.
 */
export async function removeRegion(s, region, done) {
  const gone = await attempt(() => deleteRegion(s.project.id, region.id));
  if (gone === null) {
    return;
  }
  showToast(t("ui.curation.region.deleted", { name: region.name }), { kind: "ok", actionLabel: t("ui.curation.region.undo"), timeout: UNDO_MS, onAction: () => undoDelete(s, gone, done) });
  done();
}

/**
 * Put a deleted region back.
 * @param {Object} s - the state of the tab.
 * @param {Object} gone - the region as the delete gave it.
 * @param {Function} done - read the regions again.
 * @returns {Promise<void>} resolves when put back.
 */
async function undoDelete(s, gone, done) {
  if ((await attempt(() => restoreRegion(s.project.id, gone))) !== null) {
    done();
  }
}

/**
 * Ask for the name of a new tag and put it on images (the selection, or the images of a region). Enter confirms.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {{title: string, body: string, label: string, name?: string}} words - the title, the line above the field
 *   and the button of the dialog (already translated), and the name proposed.
 * @param {Function} [tagged] - called with the name once the tag is on (it may be async).
 */
export function askTag(s, ids, words, tagged) {
  const input = el("input", { type: "text", class: "input", value: (words.name ?? "").slice(0, TAG_MAX), maxlength: String(TAG_MAX), "aria-label": t("ui.curation.region.tag_name") });
  const failure = el("p", { class: "field-error", role: "alert" });
  input.addEventListener("keydown", confirmOnEnter);
  openDialog({
    title: words.title,
    body: el("div", { class: "form" }, el("p", { text: words.body }), el("label", {}, el("span", { text: t("ui.curation.region.tag_name") }), input), failure),
    initialFocus: "input",
    actions: [{ label: words.label, kind: "primary", onClick: () => applyTag(s, ids, input.value, failure, tagged) }],
  });
}

/**
 * Put the tag on the images, refusing a name another tag already has (the server refuses an empty one).
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {string} name - the tag name asked.
 * @param {HTMLElement} failure - where a refusal is written.
 * @param {Function} [tagged] - called with the name once the tag is on.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function applyTag(s, ids, name, failure, tagged) {
  const wanted = name.trim();
  try {
    if ((await listTags(s.project.id)).some((tag) => sameTag(tag.name, wanted))) {
      failure.textContent = t("ui.curation.region.tag_exists");
      return false;
    }
    const added = await addTag(s.project.id, ids, wanted);
    await tagged?.(wanted);
    showToast(t("ui.curation.region.tag_done", { count: added.length, name: wanted }), { kind: "ok" });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    failure.textContent = errorText(error);
    return false;
  }
  return undefined;
}

/**
 * Ask for the name of a tag and put it on the images of a region, which then names its tag.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {Function} done - read the regions again once the tag is made (the row then says "Tag: name").
 */
export function makeTag(s, region, done) {
  const words = { title: t("ui.curation.region.tag_title"), body: t("ui.curation.region.tag_body", { count: region.ids.length }), label: t("ui.curation.region.tag_make"), name: region.name };
  askTag(s, region.ids, words, async (name) => {
    await changeRegion(s.project.id, region.id, { tag: name });
    done();
  });
}
