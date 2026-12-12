/**
 * What a person can do with a saved region: save a draft or a selection as one, rename, recolour, reshape, redraw
 * on the new layout, make a tag of it, delete it (with an undo). Every call that changes the server reads the
 * regions again through `done`.
 * @module components/curation/regions-actions
 */

import { ApiError, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { addTag, changeRegion, deleteRegion, readTagNames, restoreRegion, saveRegion } from "./map-api.js";
import { pointsInside } from "./map-geometry.js";
import { readPalette } from "./map-render.js";
import { hullShape, shapeOfEditing } from "./regions-edit.js";

const TAG_MAX = 40;
const UNDO_MS = 8000;

/**
 * Run a call and show a refusal in a toast.
 * @param {Function} call - the call.
 * @returns {Promise<Object|null>} the answer, or null after a refusal.
 */
async function attempt(call) {
  try {
    return await call();
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
    return null;
  }
}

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
 * @returns {Promise<void>} resolves when saved.
 */
export async function saveSelection(s, done) {
  const body = { ids: s.ids, name: defaultRegionName(s), color: defaultRegionColor(s), layout: s.map.m.data?.layout ?? null, task: s.task, type: s.project.type };
  const region = await attempt(() => saveRegion(s.project.id, body));
  if (region !== null) {
    showToast(t("ui.curation.region.saved", { name: region.name }), { kind: "ok" });
    done();
  }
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
 * Ask for the name of a tag and put it on the images of a region.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {Function} done - read the regions again once the tag is made.
 */
export function makeTag(s, region, done) {
  const input = el("input", { type: "text", class: "input", value: region.name.slice(0, TAG_MAX), maxlength: String(TAG_MAX), "aria-label": t("ui.curation.region.tag_name") });
  const failure = el("p", { class: "field-error", role: "alert" });
  openDialog({
    title: t("ui.curation.region.tag_title"),
    body: el("div", { class: "form" }, el("p", { text: t("ui.curation.region.tag_body", { count: region.ids.length }) }), el("label", {}, el("span", { text: t("ui.curation.region.tag_name") }), input), failure),
    initialFocus: "input",
    actions: [{ label: t("ui.curation.region.tag_make"), kind: "primary", onClick: () => applyTag(s, region, input.value, failure, done) }],
  });
}

/**
 * Put the tag on the images, refusing a name another tag already has.
 * @param {Object} s - the state of the tab.
 * @param {Object} region - the region.
 * @param {string} name - the tag name asked.
 * @param {HTMLElement} failure - where a refusal is written.
 * @param {Function} done - read the regions again (the row then says "Tag: name").
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function applyTag(s, region, name, failure, done) {
  const wanted = name.trim();
  try {
    const names = await readTagNames(s.project.id);
    if (names.some((existing) => existing.toLowerCase() === wanted.toLowerCase())) {
      failure.textContent = t("ui.curation.region.tag_exists");
      return false;
    }
    const answer = await addTag(s.project.id, region.ids, wanted);
    await changeRegion(s.project.id, region.id, { tag: wanted });
    showToast(t("ui.curation.region.tag_done", { count: answer.ids.length, name: wanted }), { kind: "ok" });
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
