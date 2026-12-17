/**
 * Group the files of an upload into units that must travel in the same request.
 *
 * The server pairs a segmentation mask with its photo only inside one request, so a photo and its mask must
 * never be split between two batches. A unit is a connected set of files: a mask joins every file the server's
 * rules (`masks.find_pairs`) could pair it with. Joining too many files is harmless (the unit is just bigger);
 * joining too few would lose a pair, so the rules are applied loosely here.
 * @module components/upload-units
 */

/** Extensions of a candidate mask (the same list as `masks.MASK_EXTENSIONS`). */
const MASK_EXTENSIONS = [".png", ".tif", ".tiff", ".bmp"];
/** Endings of a mask name (`masks.MASK_SUFFIXES`). */
const MASK_SUFFIXES = ["_mask", "-mask", "_gt", "-gt", "_label", "-label", "_segmentation", "-segmentation"];
/** Folders of masks and of images (`masks.MASK_FOLDERS`, `masks.IMAGE_FOLDERS`). */
const MASK_FOLDERS = ["masks", "mask"];
const IMAGE_FOLDERS = ["images", "imgs", "image", "img"];

/**
 * Split a relative path into its folder parts and its lower-cased base name.
 * @param {string} path - the path, with "/" or "\\".
 * @returns {{folder: string[], stem: string, extension: string}} the lower-cased folders, the name without
 *   extension and the extension with its dot (empty when there is none).
 */
function parsePath(path) {
  const parts = path.toLowerCase().split(/[\\/]+/).filter((part) => part !== "");
  const name = parts.pop() ?? "";
  const dot = name.lastIndexOf(".");
  return dot > 0 ? { folder: parts, stem: name.slice(0, dot), extension: name.slice(dot) } : { folder: parts, stem: name, extension: "" };
}

/**
 * Build the key under which files of a folder with a base name are looked up.
 * @param {string[]} folder - the folder parts.
 * @param {string} stem - the base name.
 * @returns {string} the key.
 */
function keyOf(folder, stem) {
  return `${folder.join("/")}\u0000${stem}`;
}

/**
 * List the keys of the images a candidate mask may belong to.
 * @param {{folder: string[], stem: string}} mask - the parsed path of the mask.
 * @returns {string[]} the same folder and name, the name without a mask ending, and the name in the parallel
 *   folders of images (when the last folder of masks is called `masks` or `mask`).
 */
function imageKeys(mask) {
  const keys = [keyOf(mask.folder, mask.stem)];
  const ending = MASK_SUFFIXES.find((suffix) => mask.stem.endsWith(suffix) && mask.stem.length > suffix.length);
  if (ending) {
    keys.push(keyOf(mask.folder, mask.stem.slice(0, -ending.length)));
  }
  const place = mask.folder.findLastIndex((part) => MASK_FOLDERS.includes(part));
  if (place >= 0) {
    for (const name of IMAGE_FOLDERS) {
      keys.push(keyOf([...mask.folder.slice(0, place), name, ...mask.folder.slice(place + 1)], mask.stem));
    }
  }
  return keys;
}

/**
 * Find the head of the set a position belongs to, flattening the path as it goes.
 * @param {number[]} root - the parent of each position; updated in place.
 * @param {number} position - the position to look up.
 * @returns {number} the head of its set.
 */
function findRoot(root, position) {
  while (root[position] !== position) {
    root[position] = root[root[position]];
    position = root[position];
  }
  return position;
}

/**
 * Group files into units that must not be split between batches.
 * @param {string[]} paths - the relative path of each file (the bare name when the browser gave no folder).
 * @returns {number[][]} the units, each a list of positions in `paths` in ascending order; the units are in the
 *   order of their first file, so the batches keep the order of the selection.
 */
export function groupUnits(paths) {
  const parsed = paths.map(parsePath);
  const byKey = new Map();
  parsed.forEach((file, position) => {
    const key = keyOf(file.folder, file.stem);
    byKey.set(key, [...(byKey.get(key) ?? []), position]);
  });
  const root = paths.map((_, position) => position);
  const find = (position) => findRoot(root, position);
  parsed.forEach((file, position) => {
    if (!MASK_EXTENSIONS.includes(file.extension)) {
      return;
    }
    for (const key of imageKeys(file)) {
      for (const other of byKey.get(key) ?? []) {
        root[find(other)] = find(position);
      }
    }
  });
  const units = new Map();
  paths.forEach((_, position) => {
    const head = find(position);
    units.set(head, [...(units.get(head) ?? []), position]);
  });
  return [...units.values()].sort((a, b) => a[0] - b[0]);
}
