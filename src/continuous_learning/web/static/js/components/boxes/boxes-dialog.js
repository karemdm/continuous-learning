/**
 * Import images that come with their boxes (bounding boxes) from COCO, YOLO or CVAT XML, or the tracks of a video
 * (MOT or CVAT for video, see `boxes-dialog-tracks.js`), or, in a segmentation
 * project, with their polygons and masks from COCO, YOLO-seg, CVAT XML or a folder of mask PNG files (the same
 * dialogs: `openShapesImport`). Two dialogs, each with the usual visible Close.
 *
 * 1. *Source*: the format, the file or folder on the computer where the app runs and, for COCO and CVAT, the
 *    folder of the images when they are not next to the file. "Preview" reads it (nothing is copied).
 * 2. *Preview and mapping*: what was found (images, boxes, the ones that would be marked complete when the files
 *    list every object, an option that is on by default), the boxes
 *    that cannot be used and why, the images that were not found (and, apart, the ones whose name matches several
 *    files), why nothing would be imported when no image was found (the button is then disabled), and the table of class names with what to do
 *    with each (see `labeled-mapping.js`, the same table as the import with classes). Below, what the boxes are
 *    for (teach from a few and keep the rest as a hidden reference, keep all to measure, or teach from all),
 *    and, under "Advanced" (closed, its summary shows the values), what to do when an image already has boxes and
 *    the task. The footer has Back on the left and the import on the right (the X and Esc close). "Import" sends the choices; the new classes are
 *    created by the server and the import runs as any other (progress card, cancel, report).
 *
 * With polygons and masks the preview also says how many masks and polygons were found, that each object is kept
 * as it is, and the names the names file does not have.
 * @module components/boxes/boxes-dialog
 */

import { openSource } from "./boxes-dialog-source.js";

export { FORMATS, SHAPE_FORMATS, reasonText } from "./boxes-dialog-parts.js";

/**
 * Open the first dialog: the format and its path.
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project that receives the images and
 *   the annotation type the boxes go to.
 * @param {Function} onStarted - called with the queued job after the dialogs closed.
 * @param {Object} [previous] - the settings to show again (when coming back from the preview).
 * @param {Array<{name: string}>} [tasks] - the tasks of the project (the images go to a new one).
 * @param {Function|null} [onTracks=null] - called with the result after the tracks of a video were imported (that
 *   import is done at once, it has no job).
 */
export function openBoxesImport(project, onStarted, previous = null, tasks = [], onTracks = null) {
  openSource("boxes", project, onStarted, previous, tasks, onTracks);
}

/**
 * Open the first dialog of the import of polygons and masks (a segmentation project): the format and its path.
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project that receives the images and
 *   the annotation type the regions go to.
 * @param {Function} onStarted - called with the queued job after the dialogs closed.
 * @param {Object} [previous] - the settings to show again (when coming back from the preview).
 * @param {Array<{name: string}>} [tasks] - the tasks of the project (the images go to a new one).
 */
export function openShapesImport(project, onStarted, previous = null, tasks = []) {
  openSource("shapes", project, onStarted, previous, tasks);
}
