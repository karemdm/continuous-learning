/**
 * Read what the person dropped on the page: loose files, and folders (their images, subfolders included).
 *
 * A file dropped on its own is always kept, so the server can say why it refuses one that is not an image.
 * Inside a dropped folder only files with an image extension are kept (the rest are counted, not sent), so a
 * folder full of other files does not upload gigabytes for nothing.
 * @module components/dropped-files
 */

/** Extensions the server imports (the same list as `images.EXTENSIONS`), for the file chooser and folders. */
export const IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"];

/** Extensions a mask can have and endings of a mask's name (the lists of `data.media.masks`). */
const MASK_EXTENSIONS = [".png", ".tif", ".tiff", ".bmp"];
const MASK_SUFFIXES = ["_mask", "-mask", "_gt", "-gt", "_label", "-label", "_segmentation", "-segmentation"];

/** The relative path of the files read from dropped folders (a `File` has no way to carry it). */
const PATHS = new WeakMap();

/**
 * Give the relative path of a file for the upload: where it was in the dropped or chosen folder, so a photo and
 * its mask can be paired by folder on the server.
 * @param {File} file - the file.
 * @returns {string} the path with "/" (`Imgs/a.jpg`), or the bare name for a loose file.
 */
export function pathOf(file) {
  return PATHS.get(file) ?? (file.webkitRelativePath || file.name);
}

/**
 * Tell whether some of the files could be the mask of another one, so the upload asks whether to keep masks with
 * their photos. Every rule of the server (`data.media.masks.find_pairs`) pairs a PNG, TIFF or BMP with a file of the
 * same base name, as it is or without a `_mask`-like ending; this test ignores the folders, so it says yes to every
 * case the server could pair (and to a few it will not).
 * @param {File[]} files - the files.
 * @returns {boolean} true when a file with a mask extension shares its base name with another file.
 */
export function mayHoldMasks(files) {
  const parts = files.map((file) => {
    const name = pathOf(file).split("/").pop().toLowerCase();
    const dot = name.lastIndexOf(".");
    return dot > 0 ? [name.slice(0, dot), name.slice(dot)] : [name, ""];
  });
  const stems = new Map();
  for (const [stem] of parts) {
    stems.set(stem, (stems.get(stem) ?? 0) + 1);
  }
  return parts.some(([stem, extension]) => {
    if (!MASK_EXTENSIONS.includes(extension)) {
      return false;
    }
    const ending = MASK_SUFFIXES.find((item) => stem.endsWith(item) && stem.length > item.length);
    return stems.get(stem) > 1 || (ending !== undefined && stems.has(stem.slice(0, -ending.length)));
  });
}

/**
 * Tell whether a file name ends like an image the app imports.
 * @param {string} name - the file name.
 * @returns {boolean} true for jpg, jpeg, png, bmp, tif, tiff and webp, in any letter case.
 */
function isImageName(name) {
  const lower = name.toLowerCase();
  return IMAGE_EXTENSIONS.some((extension) => lower.endsWith(extension));
}

/**
 * Tell whether a drag carries files (and not, say, selected text).
 * @param {DataTransfer|null} transfer - the `dataTransfer` of the drag event.
 * @returns {boolean} true when files are being dragged.
 */
export function hasFiles(transfer) {
  return Boolean(transfer) && [...transfer.types].includes("Files");
}

/**
 * Read all entries of a directory (the browser gives them in chunks).
 * @param {FileSystemDirectoryEntry} directory - the directory.
 * @returns {Promise<FileSystemEntry[]>} its entries.
 */
async function readEntries(directory) {
  const reader = directory.createReader();
  const entries = [];
  for (;;) {
    const chunk = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
    if (chunk.length === 0) {
      return entries;
    }
    entries.push(...chunk);
  }
}

/**
 * Collect the image files under an entry.
 * @param {FileSystemEntry} entry - a file or a directory.
 * @param {{files: File[], skipped: number}} found - where files are added and others are counted.
 * @param {string} [parent=""] - the path of the folder that holds the entry, with a trailing "/" (empty at the top).
 * @returns {Promise<void>} resolves when the entry is read.
 */
async function walk(entry, found, parent = "") {
  if (entry.isDirectory) {
    for (const child of await readEntries(entry)) {
      await walk(child, found, `${parent}${entry.name}/`);
    }
    return;
  }
  const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
  PATHS.set(file, `${parent}${file.name}`);
  if (isImageName(file.name)) {
    found.files.push(file);
  } else {
    found.skipped += 1;
  }
}

/**
 * Collect the files of a drop.
 * @param {DataTransfer} transfer - the `dataTransfer` of the drop event (read before the first `await`, because
 *   the browser empties it when the handler returns).
 * @returns {Promise<{files: File[], skipped: number}>} the files to send and how many files of dropped folders
 *   were left out because they are not images.
 */
export async function filesFromDrop(transfer) {
  const found = { files: [], skipped: 0 };
  const entries = [];
  for (const item of transfer.items ?? []) {
    if (item.kind !== "file") {
      continue;
    }
    const entry = item.webkitGetAsEntry?.() ?? null;
    if (entry?.isDirectory) {
      entries.push(entry);
    } else {
      const file = item.getAsFile();
      if (file) {
        found.files.push(file);
      }
    }
  }
  if (!transfer.items?.length) {
    found.files.push(...transfer.files);
  }
  for (const entry of entries) {
    await walk(entry, found);
  }
  return found;
}
