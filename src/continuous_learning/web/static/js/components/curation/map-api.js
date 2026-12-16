/**
 * The calls of the map and its regions to the server: the points, the map job, the clustering method, the install of
 * the better layout, the saved regions and the tag a region can become.
 * @module components/curation/map-api
 */

import { api } from "../../shell/api.js";

/**
 * Read the points of the map in a scope.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {number|null} task - the task scope, or null for all.
 * @returns {Promise<Object>} the map answer (`ready`, `umap`, `method`, `layout`, `fresh`, and the columns).
 */
export function readMap(projectId, type, task) {
  const scope = task === null ? "" : `&task=${task}`;
  return api(`/api/projects/${projectId}/curation/map?type=${type}${scope}`, { quiet: true });
}

/**
 * Queue the map job.
 * @param {string} projectId - the project.
 * @returns {Promise<Object>} the job.
 */
export function startMap(projectId) {
  return api(`/api/projects/${projectId}/curation/map`, { method: "POST", quiet: true });
}

/**
 * Keep the clustering method of the map for a project and queue the map job that applies it.
 * @param {string} projectId - the project.
 * @param {{method: string, k: number|null}} choice - the method and its number of clusters.
 * @returns {Promise<Object>} the job.
 */
export function setClustering(projectId, choice) {
  return api(`/api/projects/${projectId}/curation/clustering`, { method: "PUT", body: choice, quiet: true });
}

/**
 * Queue the install of the better map layout (the `umap` extra); the person agreed in the dialog.
 * @returns {Promise<Object>} the job.
 */
export function installUmap() {
  return api("/api/ml/install-extra", { method: "POST", body: { extra: "umap", consent: true }, quiet: true });
}

/**
 * Read the regions of a project and the layout of the map now.
 * @param {string} projectId - the project.
 * @returns {Promise<{layout: string|null, next: number, regions: Object[]}>} the answer (`next` is the number
 *   the next region takes in its default name).
 */
export function readRegions(projectId) {
  return api(`/api/projects/${projectId}/curation/regions`, { quiet: true });
}

/**
 * Save a region.
 * @param {string} projectId - the project.
 * @param {Object} body - `ids` or `cluster`, `name`, `color`, `shape`, `layout`, `task`, `type`.
 * @returns {Promise<Object>} the region.
 */
export function saveRegion(projectId, body) {
  return api(`/api/projects/${projectId}/curation/regions`, { method: "POST", body, quiet: true });
}

/**
 * Change a region.
 * @param {string} projectId - the project.
 * @param {string} regionId - the region.
 * @param {Object} body - any of `name`, `color`, `shape`, `ids`, `layout`.
 * @returns {Promise<Object>} the region.
 */
export function changeRegion(projectId, regionId, body) {
  return api(`/api/projects/${projectId}/curation/regions/${regionId}`, { method: "PATCH", body, quiet: true });
}

/**
 * Delete a region.
 * @param {string} projectId - the project.
 * @param {string} regionId - the region.
 * @returns {Promise<Object>} the region that was deleted (to put it back).
 */
export function deleteRegion(projectId, regionId) {
  return api(`/api/projects/${projectId}/curation/regions/${regionId}`, { method: "DELETE", quiet: true });
}

/**
 * Put a deleted region back with its id.
 * @param {string} projectId - the project.
 * @param {Object} region - the region as the delete gave it.
 * @returns {Promise<Object>} the region.
 */
export function restoreRegion(projectId, region) {
  return api(`/api/projects/${projectId}/curation/regions/restore`, { method: "POST", body: region, quiet: true });
}

/**
 * Read the names of the tags of a project.
 * @param {string} projectId - the project.
 * @returns {Promise<string[]>} the tag names.
 */
export async function readTagNames(projectId) {
  const answer = await api(`/api/projects/${projectId}/tags`, { quiet: true });
  return answer.tags.map((tag) => tag.name);
}

/**
 * Put a tag on images.
 * @param {string} projectId - the project.
 * @param {string[]} ids - the images.
 * @param {string} tag - the tag.
 * @returns {Promise<{ids: string[]}>} the images that got it now.
 */
export function addTag(projectId, ids, tag) {
  return api(`/api/projects/${projectId}/tags/add`, { method: "POST", body: { ids, tag }, quiet: true });
}
