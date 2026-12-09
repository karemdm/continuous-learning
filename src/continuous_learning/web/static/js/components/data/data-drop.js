/**
 * Drag and drop of files over the whole Data page: the overlay that says where they go, and the upload of what is
 * dropped (a dialog that is open takes the drop itself).
 * @module components/data/data-drop
 */

import { filesFromDrop, hasFiles } from "../dropped-files.js";
import { startUpload } from "./data-import.js";

/**
 * Show the overlay when files are dragged over the page (not while an import runs).
 * @param {Object} s - the state of the page.
 * @param {DragEvent} event - the event.
 */
function onDragEnter(s, event) {
  if (hasFiles(event.dataTransfer)) {
    event.preventDefault();
    s.dropDepth += 1;
    s.q("#drop-overlay").hidden = s.session !== null;
  }
}

/**
 * Say where the files may go: without `preventDefault` the browser would open the file instead of dropping it here.
 * @param {Object} s - the state of the page.
 * @param {DragEvent} event - the event.
 */
function onDragOver(s, event) {
  if (hasFiles(event.dataTransfer)) {
    event.preventDefault();
    event.dataTransfer.dropEffect = s.session === null ? "copy" : "none";
  }
}

/**
 * Hide the overlay when the files leave the page.
 * @param {Object} s - the state of the page.
 */
function onDragLeave(s) {
  s.dropDepth = Math.max(0, s.dropDepth - 1);
  if (s.dropDepth === 0) {
    s.q("#drop-overlay").hidden = true;
  }
}

/**
 * Upload the files that were dropped on the page.
 * @param {Object} s - the state of the page.
 * @param {DragEvent} event - the event.
 */
function onDrop(s, event) {
  if (!hasFiles(event.dataTransfer)) {
    return;
  }
  event.preventDefault();
  s.dropDepth = 0;
  s.q("#drop-overlay").hidden = true;
  if (document.querySelector("dialog[open]")) {
    return;
  }
  filesFromDrop(event.dataTransfer).then(({ files, skipped }) => startUpload(s, files, skipped));
}

/**
 * Listen to the four drag events of the document, for as long as the page is there.
 * @param {Object} s - the state of the page.
 */
export function wireDrop(s) {
  const options = { signal: s.signal };
  document.addEventListener("dragenter", (event) => onDragEnter(s, event), options);
  document.addEventListener("dragover", (event) => onDragOver(s, event), options);
  document.addEventListener("dragleave", () => onDragLeave(s), options);
  document.addEventListener("drop", (event) => onDrop(s, event), options);
}
