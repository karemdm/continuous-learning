/**
 * The place of a Label screen in the address of the page: the segment (or every image with Show everything),
 * "Check labels" and its choice, the geometry filter (`check=geometry`), whether the images kept to measure are
 * shown, and the image open with its position. Back, Forward, a reload and the Label link of the sidebar open the same place again; when the image
 * left the list, the one now at its position opens. The classes are kept by their own key (`class`).
 * @module components/label/label-place
 */

import { CHECKING, ISSUES } from "../../shell/image-filter.js";
import { readQuery, rememberLabelAddress, withQueryKey } from "../../shell/routes.js";

/** The segments an address of Label keeps; `all` is every image (Show everything). */
const SEGMENTS = ["to_label", "review", "labeled", "all"];

/** The levels of "Suggestions to review" an address keeps. */
const LEVELS = ["likely", "uncertain", "dont_know", "check"];

/**
 * Read the place of Label kept in an address.
 * @param {string} hash - `window.location.hash`.
 * @returns {{segment: string|null, level: string|null, includeReference: boolean, check?: string, issues?: boolean,
 *   imageId?: string, index?: number}|null} what the screen opens with (as `takeRequestedReview` gives it; `issues`
 *   for the geometry filter, every image on a screen without it), or null when the address keeps no segment, no walk
 *   and no image (the screen chooses).
 */
export function placeFromRoute(hash) {
  const query = readQuery(hash);
  const check = query.check === "flagged" ? "flagged" : query.check === "all" ? "classes" : null;
  const issues = query.check === "geometry";
  if (!SEGMENTS.includes(query.segment) && check === null && !issues && !query.image) {
    return null;
  }
  const place = {
    segment: query.segment === "all" || !SEGMENTS.includes(query.segment) ? null : query.segment,
    level: LEVELS.includes(query.level) ? query.level : null,
    includeReference: query.held === "1",
  };
  if (check !== null) {
    place.check = check;  // `classes` walks the classes of the address, every labeled image without them
  } else if (issues) {
    place.issues = true;
  }
  const index = Number.parseInt(query.at ?? "", 10);
  if (query.image) {
    Object.assign(place, { imageId: query.image, index: Number.isInteger(index) && index >= 0 ? index : 0 });
  }
  return place;
}

/**
 * Give the keys of the address that say a filter of the queue (`segment`, `level`, `check`).
 * @param {{kind: string, level?: string|null, flagged?: boolean}} filter - the filter on screen.
 * @returns {{segment: string, level: string, check: string}} the values; an empty one leaves its key out.
 */
function filterKeys(filter) {
  if (filter.kind === CHECKING) {
    return { segment: "", level: "", check: filter.flagged ? "flagged" : "all" };
  }
  if (filter.kind === ISSUES) {
    return { segment: "", level: "", check: "geometry" };
  }
  const segment = filter.kind === "status" ? "labeled" : filter.kind === "class" ? "all" : filter.kind;
  return { segment: SEGMENTS.includes(segment) ? segment : "", level: filter.level ?? "", check: "" };
}

/**
 * Keep the place of the screen in the address, in place (no new step in the history, the page is not drawn again),
 * and remember it for the Label link of the sidebar.
 * @param {Object} s - the state of the screen (`project`, `filter`, `includeHeld` and `queue`).
 */
export function keepPlace(s) {
  if (s.signal?.aborted || !s.filter) {
    return;  // the person left the page: the address is another page's now
  }
  const image = s.queue.current();
  const keys = { ...filterKeys(s.filter), held: s.includeHeld ? "1" : "", image: image?.id ?? "", at: image ? String(Math.max(0, s.queue.index())) : "" };
  let next = window.location.hash;
  for (const [key, value] of Object.entries(keys)) {
    next = withQueryKey(next, key, value);
  }
  if (next !== window.location.hash) {
    window.history.replaceState(window.history.state, "", next);
  }
  rememberLabelAddress(s.project.id, next);
}
