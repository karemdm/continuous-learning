/**
 * Searching class names by typing: case and accents are ignored ("irregular" finds "Irregulár", "co" finds
 * "Côco"), names that start with the text come first, then names where a word starts with it, then the rest.
 * @module shell/search
 */

/**
 * Make a text comparable: no accents, lower case, single spaces.
 * @param {string} text - any text.
 * @returns {string} for example "Sem defeito" gives "sem defeito" and "Côco" gives "coco".
 */
export function normalize(text) {
  return text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().replace(/\s+/g, " ").trim();
}

/**
 * Filter and rank items by a typed text.
 * @param {Array<{name: string}>} items - what to search (classes), in the order to keep among equals.
 * @param {string} query - what the person typed; empty keeps everything in order.
 * @returns {Array<{name: string}>} the matching items: name starts with the text, then a word starts with it,
 *   then the text is somewhere inside; each group keeps the original order.
 */
export function searchByName(items, query) {
  const needle = normalize(query);
  if (needle === "") {
    return items;
  }
  const groups = [[], [], []];
  for (const item of items) {
    const name = normalize(item.name);
    if (name.startsWith(needle)) {
      groups[0].push(item);
    } else if (name.includes(` ${needle}`)) {
      groups[1].push(item);
    } else if (name.includes(needle)) {
      groups[2].push(item);
    }
  }
  return groups.flat();
}
