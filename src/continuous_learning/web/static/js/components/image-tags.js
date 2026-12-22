/**
 * Image tags (`/api/projects/{id}/tags`): the calls of the API, the compact chip on a tile of a grid, and what a
 * change does to the images already on screen. A tag is a free word of the person ("bad lighting"); it is never
 * a label and never changes what a model learns. Tags are case-insensitive: "Night" and "night" are one tag.
 * @module components/image-tags
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { sendInPieces } from "./selected-images.js";

/** The most characters of a tag (the server says the same). */
export const TAG_MAX = 40;

/**
 * Give the path of the tags of a project.
 * @param {string} projectId - the project id.
 * @returns {string} the path.
 */
function tagsPath(projectId) {
  return `/api/projects/${projectId}/tags`;
}

/**
 * Read the tags of a project with how many images have each.
 * @param {string} projectId - the project id.
 * @returns {Promise<Array<{name: string, images: number}>>} the tags, sorted by name.
 */
export async function listTags(projectId) {
  return (await api(tagsPath(projectId), { quiet: true })).tags;
}

/**
 * Put a tag on images.
 * @param {string} projectId - the project id.
 * @param {string[]} ids - the images.
 * @param {string} tag - the tag as typed.
 * @returns {Promise<string[]>} the ids that got it now.
 */
export async function addTag(projectId, ids, tag) {
  return sendInPieces(ids, async (piece) => (await api(`${tagsPath(projectId)}/add`, { method: "POST", body: { ids: piece, tag }, quiet: true })).ids);
}

/**
 * Take a tag off images.
 * @param {string} projectId - the project id.
 * @param {string[]} ids - the images.
 * @param {string} tag - the tag.
 * @returns {Promise<string[]>} the ids that had it.
 */
export async function removeTag(projectId, ids, tag) {
  return sendInPieces(ids, async (piece) => (await api(`${tagsPath(projectId)}/remove`, { method: "POST", body: { ids: piece, tag }, quiet: true })).ids);
}

/**
 * Rename a tag on every image of the project.
 * @param {string} projectId - the project id.
 * @param {string} tag - the tag.
 * @param {string} to - the new name.
 * @returns {Promise<{name: string, images: number}>} the name the images have now and how many have it.
 */
export async function renameTag(projectId, tag, to) {
  return api(tagsPath(projectId), { method: "PATCH", body: { tag, to }, quiet: true });
}

/**
 * Give the key of a tag: spaces at the ends dropped, runs of spaces made one, lower case.
 * @param {string} text - the tag.
 * @returns {string} the key.
 */
function tagKey(text) {
  return text.split(/\s+/).filter(Boolean).join(" ").toLocaleLowerCase();
}

/**
 * Tell whether two tags are the same tag (case and spaces do not count).
 * @param {string} a - one tag.
 * @param {string} b - another.
 * @returns {boolean} true when they are one tag.
 */
export function sameTag(a, b) {
  return tagKey(a) === tagKey(b);
}

/**
 * Write a change of tags into images already read, so the screen shows it without asking the server again.
 * @param {Array<{id: string, tags?: string[]}>} images - the images on screen.
 * @param {{kind: string, ids?: string[], name: string, to?: string}} change - `add` or `remove` (of `name` on
 *   `ids`), or `rename` (of `name` to `to`, on every image).
 * @returns {Array<Object>} the images whose tags changed.
 */
export function applyTagChange(images, change) {
  const wanted = new Set(change.ids ?? []);
  const changed = [];
  for (const image of images) {
    const tags = image.tags ?? [];
    const has = tags.some((tag) => sameTag(tag, change.name));
    let next = null;
    if (change.kind === "add" && wanted.has(image.id) && !has) {
      next = [...tags, change.name];
    } else if (change.kind === "remove" && wanted.has(image.id) && has) {
      next = tags.filter((tag) => !sameTag(tag, change.name));
    } else if (change.kind === "rename" && has) {
      const others = tags.filter((tag) => !sameTag(tag, change.name) && !sameTag(tag, change.to));
      next = [...others, change.to];
    }
    if (next !== null) {
      image.tags = next.sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
      changed.push(image);
    }
  }
  return changed;
}

/**
 * Draw the chip of the tags of an image on its tile (or take it away when it has none): the first tag and how
 * many more, small, in a corner, so the grid stays clean.
 * @param {HTMLElement} cell - the tile.
 * @param {{tags?: string[]}} image - the image.
 */
export function paintTileTags(cell, image) {
  cell.querySelector(":scope > .thumb-tags")?.remove();
  const tags = image.tags ?? [];
  if (tags.length === 0) {
    return;
  }
  const more = tags.length > 1 ? el("span", { class: "thumb-tags-more", text: `+${tags.length - 1}` }) : null;
  cell.append(el("span", { class: "thumb-tags", title: t("ui.tags.chip", { names: tags.join(", ") }) }, icon("tag"), el("span", { class: "thumb-tags-name", text: tags[0] }), more));
}
