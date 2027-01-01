/**
 * The track of a box on a frame of a video: the number that names one object across the frames of that video, and the
 * mark of a box that was filled between two keyframes of its track and that no person has edited or confirmed yet. How
 * the editor reads and writes them, drops the mark of a box a person edits, and says them in words.
 * @module components/object-tracks
 */

/**
 * Read the track and the mark of a box of the API (absent when the box has none).
 * @param {Object} item - a stored box.
 * @returns {Object} `{track: 3, interpolated: true}` with only what the box has.
 */
export function trackRead(item) {
  const out = {};
  if (Number.isInteger(item.track) && item.track > 0) {
    out.track = item.track;
  }
  if (item.interpolated === true) {
    out.interpolated = true;
  }
  return out;
}

/**
 * Write the track and the mark of a box of the editor the way `PUT .../boxes` takes them: 0 for no track (so a track
 * taken away is sent), and the mark as it is (false confirms a filled box).
 * @param {Object} box - a box of the editor.
 * @returns {{track: number, interpolated: boolean}} the fields of the body.
 */
export function trackBody(box) {
  return { track: box.track ?? 0, interpolated: box.interpolated === true };
}

/**
 * Give a box a track, or take it away (a box without a track does not keep the key).
 * @param {Object} box - a box of the editor.
 * @param {number|null} track - the track (from 1), or null for none.
 * @returns {Object} a copy of the box with its track changed.
 */
export function withTrack(box, track) {
  const { track: _gone, ...rest } = box;
  return track ? { ...rest, track } : rest;
}

/**
 * Take the mark away from a box (a person confirmed it as it is, or edited it).
 * @param {Object} box - a box of the editor.
 * @returns {Object} the box without `interpolated`.
 */
export function confirmed(box) {
  const { interpolated: _gone, ...rest } = box;
  return rest;
}

/**
 * Drop the mark of every filled box a change moved, resized or gave another class: a person edited it, so it is a
 * keyframe of its track from now on (the server does the same when it saves).
 * @param {Object[]} before - the boxes before the change.
 * @param {Object[]} next - the boxes after it.
 * @returns {Object[]} `next`, with the mark dropped where the box changed.
 */
export function settled(before, next) {
  const old = new Map(before.map((box) => [box.id, box]));
  return next.map((box) => (box.interpolated === true && edited(old.get(box.id), box) ? confirmed(box) : box));
}

/**
 * Tell whether a change edited a box or a shape: moved it, resized it, moved a vertex of a polygon or gave it another
 * class (a new one counts as edited; the pixels of a mask change its bbox or its `png`).
 * @param {Object|undefined} was - the box before the change, if it was there.
 * @param {Object} box - the box after it.
 * @returns {boolean} true when it changed.
 */
function edited(was, box) {
  return !was || was.class_id !== box.class_id || String(was.bbox) !== String(box.bbox) || String(was.points) !== String(box.points) || was.png !== box.png;
}

/**
 * Tell the track of a box in words.
 * @param {Object} box - a box of the editor.
 * @param {Function} words - translates a text key.
 * @param {boolean} [short=false] - true for the mark of a row (`ID 3`).
 * @returns {string} for example "Track 3, filled between keyframes" (or "ID 3"); empty when it has no track.
 */
export function trackText(box, words, short = false) {
  if (!box.track) {
    return "";
  }
  if (short) {
    return words("ui.boxes.track.mark", { track: box.track });
  }
  const name = words("ui.boxes.track.named", { track: box.track });
  return box.interpolated === true ? `${name}, ${words("ui.boxes.track.filled")}` : name;
}
