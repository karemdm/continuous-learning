/**
 * The pixels of a suggested mask or region while a person corrects them (issue #808), without any screen: the working
 * grid of a suggestion is at most 1024 pixels on its long side, and the answer goes to the server at the size of the
 * image.
 * @module components/shapes/mask-fix-pixels
 */

/** The most strokes of one suggestion that Ctrl+Z can take back. */
export const STROKES_MAX = 30;

/** A piece the eraser cut off a suggestion is a crumb, not an object, below this share of the image (as on the server). */
const CRUMB_SHARE = 0.001;

/**
 * Tell whether any pixel is set.
 * @param {Uint8Array} set - the pixels, 1 where set.
 * @returns {boolean} true when at least one is set.
 */
export function anySet(set) {
  return set.some((value) => value === 1);
}

/**
 * Tell whether an edit left only a crumb of the suggestion: some pixels, all of them the model's, under a thousandth of
 * the image and fewer than the model gave. Pixels the person painted outside the suggestion are an object.
 * @param {Uint8Array} set - the pixels now.
 * @param {Uint8Array} original - the pixels as the model made them.
 * @returns {boolean} true when only a crumb is left.
 */
export function onlyCrumb(set, original) {
  let left = 0;
  let given = 0;
  for (let index = 0; index < set.length; index += 1) {
    if (set[index] === 1 && original[index] !== 1) {
      return false;
    }
    left += set[index] === 1 ? 1 : 0;
    given += original[index] === 1 ? 1 : 0;
  }
  return left > 0 && left < CRUMB_SHARE * set.length && given > left;
}

/**
 * Tell whether two sets of pixels differ.
 * @param {Uint8Array} first - the pixels.
 * @param {Uint8Array} second - the other pixels.
 * @returns {boolean} true when they are not the same.
 */
export function differs(first, second) {
  if (first.length !== second.length) {
    return true;
  }
  for (let index = 0; index < first.length; index += 1) {
    if (first[index] !== second[index]) {
      return true;
    }
  }
  return false;
}

/**
 * Give the pixels at another size: each target pixel looks at its four nearest pixels and is set when most of them
 * are, so a larger copy has smooth edges and a copy at the same size is the same pixels.
 * @param {Uint8Array} set - the pixels, 1 where set.
 * @param {{width: number, height: number}} from - the size of `set`.
 * @param {{width: number, height: number}} to - the size wanted.
 * @returns {Uint8Array} `to.width * to.height` values, 1 where set.
 */
export function rescaleSet(set, from, to) {
  if (from.width === to.width && from.height === to.height) {
    return Uint8Array.from(set);
  }
  const out = new Uint8Array(to.width * to.height);
  const stepX = from.width / to.width;
  const stepY = from.height / to.height;
  for (let row = 0; row < to.height; row += 1) {
    const y = Math.min(from.height - 1, Math.max(0, (row + 0.5) * stepY - 0.5));
    const y0 = Math.floor(y);
    const y1 = Math.min(from.height - 1, y0 + 1);
    const fy = y - y0;
    for (let column = 0; column < to.width; column += 1) {
      const x = Math.min(from.width - 1, Math.max(0, (column + 0.5) * stepX - 0.5));
      const x0 = Math.floor(x);
      const x1 = Math.min(from.width - 1, x0 + 1);
      const fx = x - x0;
      const top = set[y0 * from.width + x0] * (1 - fx) + set[y0 * from.width + x1] * fx;
      const bottom = set[y1 * from.width + x0] * (1 - fx) + set[y1 * from.width + x1] * fx;
      out[row * to.width + column] = top * (1 - fy) + bottom * fy >= 0.5 ? 1 : 0;
    }
  }
  return out;
}

/**
 * Turn the pixels into the values of an opaque grey picture: white where set, black elsewhere (what the server reads).
 * @param {Uint8Array} set - the pixels, 1 where set.
 * @returns {Uint8ClampedArray} RGBA values, four per pixel.
 */
export function rgbaOfSet(set) {
  const out = new Uint8ClampedArray(set.length * 4);
  for (let index = 0; index < set.length; index += 1) {
    const value = set[index] === 1 ? 255 : 0;
    out.set([value, value, value, 255], index * 4);
  }
  return out;
}

/**
 * Keep a snapshot of the pixels before a stroke, dropping the oldest beyond `STROKES_MAX`.
 * @param {Uint8Array[]} history - the snapshots, oldest first (changed in place).
 * @param {Uint8Array} set - the pixels now.
 */
export function remember(history, set) {
  history.push(Uint8Array.from(set));
  if (history.length > STROKES_MAX) {
    history.shift();
  }
}
