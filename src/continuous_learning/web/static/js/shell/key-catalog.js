/**
 * The keys of the shortcuts of a page that Settings must know before the page is opened (so they can be remapped and
 * checked for conflicts). The page registers its shortcut with the same `id` and takes the keys from here, so a
 * default is written once.
 * @module shell/key-catalog
 */

import { t } from "./i18n.js";

/** Label: copy the objects of the previous labeled image, and copy only some of them. */
export const LABEL_KEYS = [
  { id: "label.copy_previous", codes: ["KeyD"], shift: true, label: "Shift + D", description: () => t("ui.boxes.keys.copy") },
  { id: "label.copy_some", codes: ["KeyS"], shift: true, label: "Shift + S", description: () => t("ui.boxes.keys.copy_pick") },
];

/**
 * Give the keys of a shortcut of the catalogue.
 * @param {string} id - the id, for example "label.copy_previous".
 * @returns {{id: string, codes: string[], shift: boolean, label: string}} the keys and the id, to spread into a shortcut.
 */
export function keysOf(id) {
  const { codes, shift, label } = LABEL_KEYS.find((item) => item.id === id);
  return { id, codes, shift, label };
}
