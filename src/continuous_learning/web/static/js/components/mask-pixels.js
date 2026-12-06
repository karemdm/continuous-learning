/**
 * The pixels of the masks the brush and the eraser paint (issue #226, docs/UX.md 4.1, design of issue #203 section 3).
 * Pure functions, no page: they run the same in the browser and in Node, so the tests check what is saved.
 *
 * A mask is kept on a working grid: the image itself, or the image scaled down when it has more than
 * `WORK_PIXELS` pixels (`workSize`). Its pixels are "bits": the box around the set pixels on that grid and one bit
 * per pixel of the box, packed eight to a byte, so the undo history of a large image stays small. Bits never
 * change; every stroke makes new ones. `toJSON` gives their key, so two states of the screen compare by it.
 * The saved PNG is made from the bits at the size of the image (`fullResolution`), pixel for pixel what is shown.
 * @module components/mask-pixels
 */

/** The largest working grid, in pixels: a bigger image is painted on a grid scaled down to this. */
export const WORK_PIXELS = 4096 * 4096;
/** The brush size, pixels of the image (`[` and `]`, the slider and the field). */
export const SIZE_MIN = 1;
export const SIZE_MAX = 300;
export const SIZE_DEFAULT = 24;
/** `[` and `]` change the size by 15 % (Shift: 50 %). */
const SIZE_STEP = 1.15;
const SIZE_BIG_STEP = 1.5;
/** The ring stays between these sizes on screen when the size is changed. */
export const RING_MIN_PX = 4;
export const RING_MAX_PX = 400;
/** The slider of the size runs from 0 to this, on a log scale. */
export const SLIDER_STEPS = 1000;
/** Smooth strokes: 0 (off) to 10. */
export const SMOOTH_MAX = 10;
export const SMOOTH_DEFAULT = 3;
/** The presets S, M and L, in screen pixels (each is finger-friendly whatever the zoom). */
export const PRESETS = { S: 16, M: 32, L: 64 };
let serial = 0;

/**
 * Give the working grid of an image.
 * @param {number} width - the width of the image, pixels.
 * @param {number} height - the height of the image, pixels.
 * @param {number} [most] - the largest grid, pixels.
 * @returns {{width: number, height: number, scale: number, image: {width: number, height: number}}} the grid, its
 *   scale (1 when it is the image) and the size of the image.
 */
export function workSize(width, height, most = WORK_PIXELS) {
  const image = { width: Math.max(1, Math.round(width)), height: Math.max(1, Math.round(height)) };
  const scale = Math.min(1, Math.sqrt(most / (image.width * image.height)));
  return Object.freeze({ width: Math.max(1, Math.round(image.width * scale)), height: Math.max(1, Math.round(image.height * scale)), scale, image });
}

/**
 * Make bits.
 * @param {Object} parts - what they are.
 * @param {Object} parts.grid - the working grid (`workSize`).
 * @param {number} parts.x - the left of the box of the set pixels.
 * @param {number} parts.y - its top.
 * @param {number} parts.w - its width.
 * @param {number} parts.h - its height.
 * @param {Uint8Array} parts.packed - one bit per pixel of the box, row by row, the first pixel in the high bit.
 * @param {number} parts.count - the number of set pixels.
 * @returns {Object} the bits, frozen; `toJSON` gives their key.
 */
function makeBits({ grid, x, y, w, h, packed, count }) {
  serial += 1;
  const key = `bits-${serial}`;
  return Object.freeze({ grid, x, y, w, h, packed, count, key, toJSON: () => key });
}

/**
 * Pack the values of a box (one byte per pixel, 0 or not) into bits.
 * @param {Uint8Array} values - the values, `w * h`.
 * @param {number} w - the width of the box.
 * @param {number} h - the height of the box.
 * @returns {{packed: Uint8Array, count: number}} the bits and the number of set pixels.
 */
function pack(values, w, h) {
  const packed = new Uint8Array(Math.ceil((w * h) / 8));
  let count = 0;
  for (let index = 0; index < w * h; index += 1) {
    if (values[index]) {
      packed[index >> 3] |= 0x80 >> (index & 7);
      count += 1;
    }
  }
  return { packed, count };
}

/**
 * Give the values of the box of some bits (one byte per pixel, 1 or 0).
 * @param {Object} bits - the bits.
 * @returns {Uint8Array} `w * h` values.
 */
export function unpack(bits) {
  const values = new Uint8Array(bits.w * bits.h);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = (bits.packed[index >> 3] >> (7 - (index & 7))) & 1;
  }
  return values;
}

/**
 * Make bits from the values of a part of the grid: the box shrinks to the set pixels.
 * @param {Uint8Array} values - one byte per pixel of the part (0 or not), row by row.
 * @param {{x: number, y: number, w: number, h: number}} part - where the part is on the grid.
 * @param {Object} grid - the working grid (`workSize`).
 * @returns {Object|null} the bits, or null when no pixel is set.
 */
export function bitsFrom(values, part, grid) {
  let left = part.w;
  let right = -1;
  let top = part.h;
  let bottom = -1;
  for (let row = 0; row < part.h; row += 1) {
    const start = row * part.w;
    for (let column = 0; column < part.w; column += 1) {
      if (values[start + column]) {
        left = Math.min(left, column);
        right = Math.max(right, column);
        top = Math.min(top, row);
        bottom = row;
      }
    }
  }
  if (right < 0) {
    return null;
  }
  const w = right - left + 1;
  const h = bottom - top + 1;
  const box = new Uint8Array(w * h);
  for (let row = 0; row < h; row += 1) {
    const from = (top + row) * part.w + left;
    box.set(values.subarray(from, from + w), row * w);
  }
  return makeBits({ grid, x: part.x + left, y: part.y + top, w, h, ...pack(box, w, h) });
}

/**
 * Read the set pixels of RGBA data: a channel at or above a threshold.
 * @param {Uint8ClampedArray|Uint8Array} rgba - four bytes per pixel.
 * @param {number} [channel=3] - 3 reads the alpha (a canvas painted in colour), 0 the red (a black and white PNG).
 * @param {number} [threshold=128] - the lowest value that counts as set.
 * @returns {Uint8Array} one value per pixel, 1 or 0.
 */
export function valuesOf(rgba, channel = 3, threshold = 128) {
  const values = new Uint8Array(rgba.length / 4);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = rgba[index * 4 + channel] >= threshold ? 1 : 0;
  }
  return values;
}

/**
 * Tell whether a pixel of the grid is set.
 * @param {Object|null} bits - the bits.
 * @param {number} px - the column on the grid.
 * @param {number} py - the row on the grid.
 * @returns {boolean} true when it is set.
 */
export function bitsHas(bits, px, py) {
  if (!bits) {
    return false;
  }
  const column = Math.floor(px) - bits.x;
  const row = Math.floor(py) - bits.y;
  if (column < 0 || row < 0 || column >= bits.w || row >= bits.h) {
    return false;
  }
  const index = row * bits.w + column;
  return ((bits.packed[index >> 3] >> (7 - (index & 7))) & 1) === 1;
}

/**
 * Write the values of some bits into a part of the grid (1 where set; the other values stay).
 * @param {Object|null} bits - the bits.
 * @param {Uint8Array} values - the values of the part, changed in place.
 * @param {{x: number, y: number, w: number, h: number}} part - where the part is on the grid.
 * @param {number} [value=1] - the value written.
 */
export function paintInto(bits, values, part, value = 1) {
  if (!bits) {
    return;
  }
  const own = unpack(bits);
  const left = Math.max(bits.x, part.x);
  const right = Math.min(bits.x + bits.w, part.x + part.w);
  const top = Math.max(bits.y, part.y);
  const bottom = Math.min(bits.y + bits.h, part.y + part.h);
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      if (own[(y - bits.y) * bits.w + (x - bits.x)]) {
        values[(y - part.y) * part.w + (x - part.x)] = value;
      }
    }
  }
}

/**
 * Give the box that holds two boxes.
 * @param {{x: number, y: number, w: number, h: number}|null} a - a box, or null.
 * @param {{x: number, y: number, w: number, h: number}|null} b - another box, or null.
 * @returns {{x: number, y: number, w: number, h: number}|null} the box around both, or null when both are null.
 */
export function joinBoxes(a, b) {
  if (!a || a.w <= 0 || a.h <= 0) {
    return b && b.w > 0 && b.h > 0 ? { x: b.x, y: b.y, w: b.w, h: b.h } : null;
  }
  if (!b || b.w <= 0 || b.h <= 0) {
    return { x: a.x, y: a.y, w: a.w, h: a.h };
  }
  const x = Math.min(a.x, b.x);
  const y = Math.min(a.y, b.y);
  return { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y };
}

/**
 * Join or cut two masks of the same grid.
 * @param {Object|null} a - the first bits.
 * @param {Object|null} b - the second bits.
 * @param {"union"|"subtract"} how - `a` with `b` added, or `a` without `b`.
 * @returns {Object|null} the new bits, `a` itself when `b` changes nothing, or null when nothing is left.
 */
export function combine(a, b, how) {
  if (!b) {
    return a;
  }
  if (!a) {
    return how === "union" ? b : null;
  }
  const part = how === "union" ? joinBoxes(a, b) : { x: a.x, y: a.y, w: a.w, h: a.h };
  const values = new Uint8Array(part.w * part.h);
  paintInto(a, values, part);
  paintInto(b, values, part, how === "union" ? 1 : 0);
  return bitsFrom(values, part, a.grid);
}

/**
 * Set every pixel within a distance of a segment (a round brush moved from one point to the next; a click is a
 * segment of no length, a disc).
 * @param {Uint8Array} values - the values of the whole grid, changed in place.
 * @param {{width: number, height: number}} grid - the working grid.
 * @param {number[]} from - `[x, y]` on the grid.
 * @param {number[]} to - `[x, y]` on the grid.
 * @param {number} radius - half the size of the brush, pixels of the grid.
 * @param {number} [value] - what the pixels under the brush take: 1 to paint (the default), 0 to erase.
 * @returns {{x: number, y: number, w: number, h: number}|null} the box of the pixels it may have set, or null.
 */
export function stampSegment(values, grid, from, to, radius, value = 1) {
  const { width, height } = grid;
  const r = Math.max(0.5, radius);
  const left = Math.max(0, Math.floor(Math.min(from[0], to[0]) - r));
  const right = Math.min(width - 1, Math.ceil(Math.max(from[0], to[0]) + r));
  const top = Math.max(0, Math.floor(Math.min(from[1], to[1]) - r));
  const bottom = Math.min(height - 1, Math.ceil(Math.max(from[1], to[1]) + r));
  if (left > right || top > bottom) {
    return null;
  }
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const length = dx * dx + dy * dy;
  const limit = r * r;
  for (let y = top; y <= bottom; y += 1) {
    const cy = y + 0.5;
    for (let x = left; x <= right; x += 1) {
      const cx = x + 0.5;
      const along = length === 0 ? 0 : Math.max(0, Math.min(1, ((cx - from[0]) * dx + (cy - from[1]) * dy) / length));
      const ex = cx - (from[0] + along * dx);
      const ey = cy - (from[1] + along * dy);
      if (ex * ex + ey * ey <= limit) {
        values[y * width + x] = value;
      }
    }
  }
  return { x: left, y: top, w: right - left + 1, h: bottom - top + 1 };
}

/**
 * Mark the unset pixels of a box that an unset path joins to a start (4 neighbours).
 * @param {Uint8Array} values - the values of the box (1 set).
 * @param {number} w - its width.
 * @param {number} h - its height.
 * @param {number[]} starts - the indexes to start from (set ones are skipped).
 * @returns {{reached: Uint8Array, edge: boolean}} the reached pixels and whether one is on the border of the box.
 */
function flood(values, w, h, starts) {
  const reached = new Uint8Array(w * h);
  const stack = [];
  let edge = false;
  for (const start of starts) {
    if (!values[start] && !reached[start]) {
      reached[start] = 1;
      stack.push(start);
    }
  }
  while (stack.length > 0) {
    const index = stack.pop();
    const x = index % w;
    const y = (index - x) / w;
    if (x === 0 || y === 0 || x === w - 1 || y === h - 1) {
      edge = true;
    }
    const around = [x > 0 ? index - 1 : -1, x < w - 1 ? index + 1 : -1, y > 0 ? index - w : -1, y < h - 1 ? index + w : -1];
    for (const next of around) {
      if (next >= 0 && !values[next] && !reached[next]) {
        reached[next] = 1;
        stack.push(next);
      }
    }
  }
  return { reached, edge };
}

/**
 * Fill the holes of a mask: every unset pixel that no unset path joins to the border of its box (Fill holes).
 * @param {Object|null} bits - the bits.
 * @returns {Object|null} new bits, or the same ones when there is no hole.
 */
export function fillHoles(bits) {
  if (!bits) {
    return bits;
  }
  const values = unpack(bits);
  const { w, h } = bits;
  const border = [];
  for (let x = 0; x < w; x += 1) {
    border.push(x, (h - 1) * w + x);
  }
  for (let y = 0; y < h; y += 1) {
    border.push(y * w, y * w + w - 1);
  }
  const { reached } = flood(values, w, h, border);
  let filled = false;
  for (let index = 0; index < values.length; index += 1) {
    if (!values[index] && !reached[index]) {
      values[index] = 1;
      filled = true;
    }
  }
  return filled ? bitsFrom(values, bits, bits.grid) : bits;
}

/**
 * Fill the area a closed outline of a mask holds around a point (Alt+click with the brush).
 * @param {Object|null} bits - the bits.
 * @param {number} px - the column of the click on the grid.
 * @param {number} py - the row of the click on the grid.
 * @returns {Object|null} new bits, or null when the point is on the mask or no closed outline is around it.
 */
export function fillInside(bits, px, py) {
  if (!bits) {
    return null;
  }
  const column = Math.floor(px) - bits.x;
  const row = Math.floor(py) - bits.y;
  if (column <= 0 || row <= 0 || column >= bits.w - 1 || row >= bits.h - 1) {
    return null;
  }
  const values = unpack(bits);
  const start = row * bits.w + column;
  if (values[start]) {
    return null;
  }
  const { reached, edge } = flood(values, bits.w, bits.h, [start]);
  if (edge) {
    return null;
  }
  for (let index = 0; index < values.length; index += 1) {
    values[index] |= reached[index];
  }
  return bitsFrom(values, bits, bits.grid);
}

/**
 * Give the box of a mask relative to the image and the share of the image it covers.
 * @param {Object} bits - the bits.
 * @returns {{bbox: number[], area: number}} `[x, y, w, h]` (0 to 1) and the share.
 */
export function bitsExtent(bits) {
  return {
    bbox: [bits.x / bits.grid.width, bits.y / bits.grid.height, bits.w / bits.grid.width, bits.h / bits.grid.height],
    area: bits.count / (bits.grid.width * bits.grid.height),
  };
}

/**
 * Give the pixels of a mask at the size of the image: each pixel of the image takes the pixel of the grid it lies
 * on, so the saved file is what is shown.
 * @param {Object} bits - the bits.
 * @returns {Uint8Array} one value per pixel of the image (`bits.grid.image`), 1 or 0.
 */
export function fullResolution(bits) {
  const { width, height } = bits.grid.image;
  const values = new Uint8Array(width * height);
  const own = unpack(bits);
  const columns = new Int32Array(width);
  for (let x = 0; x < width; x += 1) {
    columns[x] = Math.floor((x * bits.grid.width) / width) - bits.x;
  }
  for (let y = 0; y < height; y += 1) {
    const row = Math.floor((y * bits.grid.height) / height) - bits.y;
    if (row < 0 || row >= bits.h) {
      continue;
    }
    for (let x = 0; x < width; x += 1) {
      const column = columns[x];
      if (column >= 0 && column < bits.w && own[row * bits.w + column]) {
        values[y * width + x] = 1;
      }
    }
  }
  return values;
}

/**
 * Tell whether the pixels of a mask must be sent with a save: they were painted since the last save, or an undo
 * went back to pixels that are no longer the stored ones.
 * @param {Object} item - the mask now (`bits` when painted here, `png` the stored file it came from).
 * @param {Object|null} before - the same object at the last save, or null when it is new.
 * @returns {boolean} true when the pixels go with the save.
 */
export function maskChanged(item, before) {
  if (!before) {
    return true;
  }
  if (item.bits) {
    return item.bits !== before.bits;
  }
  return Boolean(before.bits) || before.png !== item.png;
}

/**
 * Change the size of the brush by a step (`[` and `]`).
 * @param {number} size - the size now, pixels of the image.
 * @param {boolean} grow - true to make it bigger.
 * @param {boolean} big - Shift: 50 % instead of 15 %.
 * @returns {number} the new size, at least one pixel more or less, between `SIZE_MIN` and `SIZE_MAX`.
 */
export function stepSize(size, grow, big) {
  const factor = big ? SIZE_BIG_STEP : SIZE_STEP;
  const next = grow ? Math.max(size + 1, Math.round(size * factor)) : Math.min(size - 1, Math.round(size / factor));
  return Math.min(SIZE_MAX, Math.max(SIZE_MIN, next));
}

/**
 * Keep a size whose ring is between `RING_MIN_PX` and `RING_MAX_PX` on screen (and within the sizes offered).
 * @param {number} size - the size asked for, pixels of the image.
 * @param {number} screenPerPixel - screen pixels per pixel of the image (the zoom).
 * @returns {number} the size kept.
 */
export function clampSize(size, screenPerPixel) {
  const high = Math.max(SIZE_MIN, Math.min(SIZE_MAX, Math.floor(RING_MAX_PX / screenPerPixel)));
  const low = Math.min(high, Math.max(SIZE_MIN, Math.ceil(RING_MIN_PX / screenPerPixel)));
  return Math.round(Math.min(high, Math.max(low, size)));
}

/**
 * Turn a position of the size slider into a size (log scale).
 * @param {number} step - 0 to `SLIDER_STEPS`.
 * @returns {number} the size, pixels of the image.
 */
export function sizeOfSlider(step) {
  return Math.round(SIZE_MIN * (SIZE_MAX / SIZE_MIN) ** (step / SLIDER_STEPS));
}

/**
 * Turn a size into a position of the slider (log scale).
 * @param {number} size - the size, pixels of the image.
 * @returns {number} 0 to `SLIDER_STEPS`.
 */
export function sliderOfSize(size) {
  return Math.round((SLIDER_STEPS * Math.log(Math.max(SIZE_MIN, size) / SIZE_MIN)) / Math.log(SIZE_MAX / SIZE_MIN));
}

/**
 * Give the size of a preset at the zoom now.
 * @param {"S"|"M"|"L"} name - the preset.
 * @param {number} screenPerPixel - screen pixels per pixel of the image.
 * @returns {number} the size, pixels of the image.
 */
export function presetSize(name, screenPerPixel) {
  return Math.min(SIZE_MAX, Math.max(SIZE_MIN, Math.round(PRESETS[name] / screenPerPixel)));
}

/**
 * Move the brush toward the pointer with smooth strokes on: the higher the level, the slower it follows.
 * @param {number[]} last - where the brush was.
 * @param {number[]} pointer - where the pointer is.
 * @param {number} level - 0 (follows at once) to `SMOOTH_MAX`.
 * @returns {number[]} where the brush goes.
 */
export function smoothPoint(last, pointer, level) {
  const share = 1 / (1 + Math.max(0, level) / 2);
  return [last[0] + (pointer[0] - last[0]) * share, last[1] + (pointer[1] - last[1]) * share];
}

/**
 * Tell where the ring goes from a finger: above it, or below it when the finger is near the top of the canvas
 * (so it never leaves the screen).
 * @param {number} fingerY - the finger, screen pixels.
 * @param {number} top - the top of the canvas, screen pixels.
 * @param {number} offset - the offset of the ring (`--brush-offset-touch`).
 * @returns {number} the screen pixels to add to the finger: `-offset` or `offset`.
 */
export function ringOffset(fingerY, top, offset) {
  return fingerY - top < offset ? offset : -offset;
}
