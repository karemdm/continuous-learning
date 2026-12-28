/**
 * The window of the image grid: only the rows on screen (and a few around them) are in the page, the rows above and
 * below are empty space of the same height, and the images come from the server by pages as their rows get near the
 * screen. A position whose page is not read yet shows a placeholder box until it comes.
 * @module components/grid/grid-window
 */

import { api } from "../../shell/api.js";
import { filterQuery } from "../../shell/image-filter.js";
import { SHAPE_TYPES } from "../../shell/types.js";
import { buildCell, markCell, paintClass, pendingCell } from "./grid-cells.js";

/** The images asked of the server at once. */
export const PAGE_SIZE = 120;

/** Images asked at once when the ids of every matching image are read (the most the list route gives). */
const IDS_PAGE = 500;
/** The rows drawn above and below the screen, so a short scroll shows boxes at once. */
const SPARE_ROWS = 3;
/** How long the boxes drawn must stay the same before their pictures are asked for (ms): a fast scroll asks none. */
const PICTURE_DELAY = 100;

/**
 * Work out which rows and positions to draw.
 * @param {Object} view - where the grid is.
 * @param {number} view.top - the top of the list (of its first row, drawn or not), from the top of the screen (px).
 * @param {number} view.viewTop - the top of the visible part of the screen (px).
 * @param {number} view.viewBottom - its bottom (px).
 * @param {number} view.rowHeight - the height of a row with its gap (px).
 * @param {number} view.columns - the boxes per row.
 * @param {number} view.total - the images of the list.
 * @param {number} [view.spare] - the rows drawn above and below the screen.
 * @returns {{firstRow: number, lastRow: number, rows: number, from: number, to: number}} the rows drawn (`lastRow`
 *   excluded), the rows of the whole list and the positions drawn (`to` excluded).
 */
export function visibleRange({ top, viewTop, viewBottom, rowHeight, columns, total, spare = SPARE_ROWS }) {
  const rows = Math.ceil(total / Math.max(1, columns));
  const height = Math.max(1, rowHeight);
  const firstRow = Math.max(0, Math.min(rows, Math.floor((viewTop - top) / height) - spare));
  const lastRow = Math.max(firstRow, Math.min(rows, Math.ceil((viewBottom - top) / height) + spare));
  return { firstRow, lastRow, rows, from: firstRow * columns, to: Math.min(total, lastRow * columns) };
}

/**
 * Find the element that scrolls the grid: the closest parent that scrolls (the body of a dialog), else the page.
 * @param {HTMLElement} node - the list.
 * @returns {HTMLElement} the scrolling element.
 */
function findScroller(node) {
  for (let at = node.parentElement; at && at !== document.body; at = at.parentElement) {
    if (/(auto|scroll)/.test(getComputedStyle(at).overflowY)) {
      return at;
    }
  }
  return document.scrollingElement;
}

/**
 * Measure the grid as the browser lays it out: the boxes per row and the height of a row (a box is square).
 * @param {Object} s - the state of the grid.
 * @returns {{columns: number, rowHeight: number}|null} null while the grid is hidden.
 */
export function measure(s) {
  if (!s.list.isConnected || s.list.clientWidth === 0) {
    return null;
  }
  const style = getComputedStyle(s.list);
  const tracks = style.gridTemplateColumns.split(" ").filter(Boolean);
  const width = parseFloat(tracks[0]) || s.list.clientWidth;
  return { columns: Math.max(1, tracks.length), rowHeight: width + (parseFloat(style.rowGap) || 0) };
}

/**
 * Give the part of the screen the grid can be seen in.
 * @param {Object} s - the state of the grid.
 * @returns {{viewTop: number, viewBottom: number}} its top and bottom (px from the top of the screen).
 */
function viewport(s) {
  if (!s.scroller?.isConnected || !s.scroller.contains(s.list)) {
    s.scroller = findScroller(s.list);
  }
  if (s.scroller === document.scrollingElement) {
    return { viewTop: 0, viewBottom: window.innerHeight };
  }
  const box = s.scroller.getBoundingClientRect();
  return { viewTop: Math.max(0, box.top), viewBottom: Math.min(window.innerHeight, box.bottom) };
}

/**
 * Give the box drawn for a position, or null when its row is not drawn.
 * @param {Object} s - the state of the grid.
 * @param {number} index - the position.
 * @returns {HTMLElement|null} the list item.
 */
export function cellAt(s, index) {
  return index >= s.drawn.from && index < s.drawn.to ? s.list.children[index - s.drawn.from] ?? null : null;
}

/**
 * Tell whether an image was added since the time the grid marks as new (an import).
 * @param {Object} s - the state of the grid.
 * @param {Object|undefined} image - the image (nothing for a position not read yet).
 * @returns {boolean} true when it is new.
 */
export function isNewImage(s, image) {
  return s.newSince !== null && Boolean(image) && image.added >= s.newSince;
}

/**
 * Build the box of a position: the tile of its image, or a placeholder while its page is read.
 * @param {Object} s - the state of the grid.
 * @param {number} index - the position.
 * @returns {HTMLElement} the list item.
 */
function cellFor(s, index) {
  const image = s.images[index];
  const cell = image ? buildCell(image, index, s.classes, SHAPE_TYPES.has(s.scope.type)) : pendingCell(index);
  cell.setAttribute("aria-posinset", String(index + 1));
  cell.setAttribute("aria-setsize", String(s.total));
  if (image) {
    cell.setAttribute("aria-selected", String(s.selected.has(image.id)));
    s.decorate?.(cell, image);
    if (isNewImage(s, image)) {
      markCell(cell);
    }
  }
  return cell;
}

/**
 * Ask for the pictures of the boxes drawn: their `data-src` becomes their `src`.
 * @param {Object} s - the state of the grid.
 */
export function showPictures(s) {
  s.pictureTimer = 0;
  if (s.signal.aborted) {
    return;
  }
  for (const picture of s.list.querySelectorAll(".thumb-img[data-src]")) {
    picture.src = picture.dataset.src;
    picture.removeAttribute("data-src");
  }
}

/**
 * Ask for the pictures of the boxes drawn once they stay the same for `PICTURE_DELAY`. A fast scroll passes thousands
 * of boxes; asking for each of their pictures would fill the queue of the browser, which then refuses the requests
 * of the boxes on screen and leaves them blank.
 * @param {Object} s - the state of the grid.
 */
function queuePictures(s) {
  window.clearTimeout(s.pictureTimer);
  s.pictureTimer = window.setTimeout(() => showPictures(s), PICTURE_DELAY);
}

/**
 * Take a box out of the list and stop reading its picture, so the boxes on screen do not wait behind the pictures of
 * the boxes already gone.
 * @param {HTMLElement} cell - the list item.
 */
function dropCell(cell) {
  cell.querySelector(".thumb-img")?.removeAttribute("src");
  cell.remove();
}

/**
 * Put in the list the boxes of the positions `from` to `to`, keeping the boxes already drawn (their pictures and the
 * focus stay).
 * @param {Object} s - the state of the grid.
 * @param {number} from - the first position.
 * @param {number} to - the position after the last one.
 */
function swapCells(s, from, to) {
  const drawn = s.drawn;
  if (to <= drawn.from || from >= drawn.to) {
    const cells = [];
    for (let index = from; index < to; index += 1) {
      cells.push(cellFor(s, index));
    }
    [...s.list.children].forEach(dropCell);
    s.list.append(...cells);
  } else {
    for (; drawn.from < from; drawn.from += 1) {
      dropCell(s.list.firstElementChild);
    }
    for (; drawn.to > to; drawn.to -= 1) {
      dropCell(s.list.lastElementChild);
    }
    const before = [];
    for (let index = from; index < drawn.from; index += 1) {
      before.push(cellFor(s, index));
    }
    const after = [];
    for (let index = drawn.to; index < to; index += 1) {
      after.push(cellFor(s, index));
    }
    s.list.prepend(...before);
    s.list.append(...after);
  }
  s.drawn = { from, to };
}

/**
 * Keep one box the Tab key lands on: the active one, or the first drawn when the active one is off screen.
 * @param {Object} s - the state of the grid.
 */
export function syncTabStop(s) {
  const active = cellAt(s, s.activeIndex);
  for (const cell of s.list.children) {
    cell.tabIndex = cell === active || (active === null && cell === s.list.firstElementChild) ? 0 : -1;
  }
}

/**
 * Draw the rows on screen and ask for the pages they need.
 * @param {Object} s - the state of the grid.
 */
export function draw(s) {
  const size = measure(s);
  if (size === null) {
    return;  // hidden (another tab): drawn again when it shows
  }
  if (s.total === 0) {
    s.list.replaceChildren();
    s.drawn = { from: 0, to: 0 };
    s.list.style.paddingBlock = "";
    return;
  }
  const range = visibleRange({ top: s.list.getBoundingClientRect().top, ...viewport(s), ...size, total: s.total });
  s.list.style.paddingBlock = `${range.firstRow * size.rowHeight}px ${(range.rows - range.lastRow) * size.rowHeight}px`;
  if (range.from !== s.drawn.from || range.to !== s.drawn.to) {
    swapCells(s, range.from, range.to);
    syncTabStop(s);
    queuePictures(s);
  }
  for (let page = Math.floor(range.from / PAGE_SIZE); page * PAGE_SIZE < range.to; page += 1) {
    if (s.pages.get(page) !== "failed") {
      loadPage(s, page);  // a failed page waits for Try again: asking it at every scroll makes the message flash
    }
  }
}

/**
 * Draw again at the next frame (many scroll events make one drawing).
 * @param {Object} s - the state of the grid.
 */
export function schedule(s) {
  if (!s.frame) {
    s.frame = window.requestAnimationFrame(() => {
      s.frame = 0;
      draw(s);
    });
  }
}

/**
 * Put the tiles of a page that came in place of their placeholders.
 * @param {Object} s - the state of the grid.
 */
function fillPending(s) {
  for (const cell of [...s.list.querySelectorAll(".thumb.is-pending")]) {
    const index = Number(cell.dataset.index);
    if (s.images[index]) {
      const focused = cell === document.activeElement;
      const tile = cellFor(s, index);
      cell.replaceWith(tile);
      if (focused) {
        tile.focus();
      }
    }
  }
  syncTabStop(s);
  queuePictures(s);
}

/**
 * Read the pages of the list the filter and the scope match, one after the other, from the first.
 * @param {Object} s - the state of the grid.
 * @param {Function} visit - called with the images of each page; it returns true to stop reading.
 * @returns {Promise<boolean>} false when the list changed or a request failed (what was read is not to be used).
 */
async function readMatching(s, visit) {
  const mine = s.generation;
  const extra = new URLSearchParams(Object.entries(s.scope).flatMap(([key, value]) => [value].flat().map((one) => [key, one]))).toString();
  try {
    for (let offset = 0; offset === 0 || offset < s.total; offset += IDS_PAGE) {
      const path = `/api/projects/${s.projectId}/images?offset=${offset}&limit=${IDS_PAGE}&${filterQuery(s.filter)}${extra ? `&${extra}` : ""}`;
      const data = await api(path, { quiet: true });
      if (mine !== s.generation || s.signal.aborted) {
        return false;
      }
      if (data.items.length === 0 || visit(data.items)) {
        break;
      }
    }
  } catch {
    return false;
  }
  return true;
}

/**
 * Read the ids of every image the filter and the scope match, not only the pages on screen.
 * @param {Object} s - the state of the grid.
 * @returns {Promise<string[]|null>} the ids in list order, or null when the list changed or a request failed
 *   (nothing is selected then).
 */
export async function readMatchingIds(s) {
  const ids = [];
  const read = await readMatching(s, (items) => {
    ids.push(...items.map((image) => image.id));
    return false;
  });
  return read ? ids : null;
}

/**
 * Give the selected images as the server describes them (class, flag, tags, reference), also the ones whose page
 * is not read yet: the pages on screen are used as they are and the others are read from the server.
 * @param {Object} s - the state of the grid.
 * @returns {Promise<Array<Object>|null>} the images, or null when the list changed or a request failed.
 */
export async function readSelectedImages(s) {
  const images = s.images.filter((image) => image && s.selected.has(image.id));
  if (images.length >= s.selected.size) {
    return images;
  }
  const have = new Set(images.map((image) => image.id));
  const read = await readMatching(s, (items) => {
    images.push(...items.filter((image) => s.selected.has(image.id) && !have.has(image.id)));
    return images.length >= s.selected.size;
  });
  return read ? images : null;
}

/**
 * Read one page of images from the server (once; a page that failed is asked again, and `s.unreachable` tells
 * whether the server could not be reached).
 * @param {Object} s - the state of the grid.
 * @param {number} page - the page (positions `page * PAGE_SIZE` on).
 * @returns {Promise<boolean>} true when the page came now.
 */
export async function loadPage(s, page) {
  if (s.signal.aborted || (s.pages.has(page) && s.pages.get(page) !== "failed")) {
    return false;
  }
  s.pages.set(page, "loading");
  s.changed();
  const mine = s.generation;
  try {
    const extra = new URLSearchParams(Object.entries(s.scope).flatMap(([key, value]) => [value].flat().map((one) => [key, one]))).toString();
    const path = `/api/projects/${s.projectId}/images?offset=${page * PAGE_SIZE}&limit=${PAGE_SIZE}&${filterQuery(s.filter)}${extra ? `&${extra}` : ""}`;
    const data = await api(path, { quiet: true });
    if (mine !== s.generation || s.signal.aborted) {
      return false;
    }
    data.items.forEach((image, at) => {
      s.images[page * PAGE_SIZE + at] = image;
    });
    s.pages.set(page, "done");
    const total = data.items.length === 0 && page === 0 ? 0 : data.total;
    if (total !== s.total) {
      s.total = total;
      s.drawn = { from: 0, to: 0 };  // the number of rows changed: every box is drawn again
      s.list.replaceChildren();
    }
    draw(s);
    fillPending(s);
    return true;
  } catch (error) {
    if (mine === s.generation) {
      s.pages.set(page, "failed");
      s.unreachable = error.status === 0;
    }
    return false;
  } finally {
    if (mine === s.generation) {
      s.changed();
    }
  }
}

/**
 * Read the page of a position when it is not read yet.
 * @param {Object} s - the state of the grid.
 * @param {number} index - the position.
 * @returns {Promise<Object|null>} the image there (null when it cannot be read).
 */
export async function ensureImage(s, index) {
  if (!s.images[index] && index >= 0 && index < s.total) {
    await loadPage(s, Math.floor(index / PAGE_SIZE));
  }
  return s.images[index] ?? null;
}

/**
 * Read images of the grid again, so it follows a label saved elsewhere since their page was read (Label in another
 * tab, the CLI): the images only, in the same annotation type, whatever the filter, in one request; the tile of each
 * one that changed is painted again.
 * @param {Object} s - the state of the grid.
 * @param {number[]} indexes - the positions (the images of the first one's state are read, at most 500).
 * @returns {Promise<Map<number, Object>>} the images as they are now, by position, only those that changed.
 */
async function readImagesAgain(s, indexes) {
  const changed = new Map();
  const known = indexes.filter((index) => s.images[index]).slice(0, IDS_PAGE);
  if (known.length === 0) {
    return changed;
  }
  const state = s.images[known[0]].image_state ?? "active";
  const same = known.filter((index) => (s.images[index].image_state ?? "active") === state);
  const query = new URLSearchParams({
    ids: same.map((index) => s.images[index].id).join(","),
    image_state: state,
    limit: String(same.length),
  });
  for (const key of ["type", "show_reference"]) {
    if (s.scope[key] !== undefined) {
      query.set(key, s.scope[key]);
    }
  }
  if (s.filter.includeReference) {
    query.set("include_reference", "true");
  }
  const before = new Map(same.map((index) => [index, s.images[index]]));
  let items;
  try {
    items = (await api(`/api/projects/${s.projectId}/images?${query}`, { quiet: true })).items;
  } catch (error) {
    return changed;  // what the grid has stays
  }
  const fresh = new Map(items.map((image) => [image.id, image]));
  for (const [index, image] of before) {
    const now = fresh.get(image.id);
    if (!now || s.images[index] !== image || JSON.stringify(now) === JSON.stringify(image)) {
      continue;
    }
    s.images[index] = now;
    changed.set(index, now);
    const cell = cellAt(s, index);
    if (cell) {
      paintClass(cell, now, s.classes, SHAPE_TYPES.has(s.scope.type));
    }
  }
  return changed;
}

/**
 * Read the image of a position again (see `readImagesAgain`).
 * @param {Object} s - the state of the grid.
 * @param {number} index - the position.
 * @returns {Promise<Object|null>} the image as it is now when it changed; null when it did not, or cannot be read.
 */
export async function readAgain(s, index) {
  return (await readImagesAgain(s, [index])).get(index) ?? null;
}

/**
 * Read again the images whose tiles are drawn, so a label saved elsewhere shows when the tab is back.
 * @param {Object} s - the state of the grid.
 * @returns {Promise<void>}
 */
export async function readShownAgain(s) {
  const indexes = [];
  for (let index = s.drawn.from; index < s.drawn.to; index++) {
    indexes.push(index);
  }
  await readImagesAgain(s, indexes);
}

/**
 * Scroll so the row of a position is on screen, and draw it.
 * @param {Object} s - the state of the grid.
 * @param {number} index - the position.
 * @param {string} [block] - "nearest" moves as little as it can, "center" puts the row in the middle.
 */
export function scrollToIndex(s, index, block = "nearest") {
  const size = measure(s);
  if (size === null) {
    return;
  }
  const { viewTop, viewBottom } = viewport(s);
  const rowTop = s.list.getBoundingClientRect().top + Math.floor(index / size.columns) * size.rowHeight;
  const rowBottom = rowTop + size.rowHeight;
  let delta = 0;
  if (block === "center") {
    delta = rowTop - (viewTop + viewBottom - size.rowHeight) / 2;
  } else if (rowTop < viewTop) {
    delta = rowTop - viewTop;
  } else if (rowBottom > viewBottom) {
    delta = rowBottom - viewBottom;
  }
  if (delta !== 0) {
    s.scroller.scrollBy({ top: delta, behavior: "instant" });
  }
  draw(s);
}
