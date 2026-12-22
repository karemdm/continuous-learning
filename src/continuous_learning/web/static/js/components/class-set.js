/**
 * The classes of an image as the lists, tiles and the lightbox show them. In a project with several classes per
 * image the label has `classes` (every class, `class_id` first), and an image marked "none of these" is labelled
 * with none of them: the Label screen gives it a label with no class (`adaptNone`), the image list says it with
 * `complete` and no `label` (a type of boxes has a `status` instead).
 * @module components/class-set
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { personChip } from "./provenance-chip.js";

/**
 * Give every class of the label of an image.
 * @param {Object} image - the image, with its `label` (or null).
 * @returns {string[]} the class ids, the first one first; empty without a label or for "none of these".
 */
export function labelClasses(image) {
  const label = image?.label;
  if (!label) {
    return [];
  }
  if (label.classes?.length) {
    return label.classes;
  }
  return label.class_id ? [label.class_id] : [];
}

/**
 * Tell whether an image is marked "none of these" (labelled with none of the classes).
 * @param {Object} image - the image.
 * @returns {boolean} true for an image with a label of no class, or complete with no label and no status.
 */
export function isNoneOfThese(image) {
  if (!image) {
    return false;
  }
  return image.label ? labelClasses(image).length === 0 : Boolean(image.complete && !image.status);
}

/**
 * Give an image of the list marked "none of these" a label with no class, so every part of the Label screen sees
 * it labelled.
 * @param {Object} image - the image as the list gives it (changed in place).
 */
export function adaptNone(image) {
  if (!image.label && image.complete && !image.status) {
    image.label = { class_id: null, classes: [], source: "human", rev: 0 };
  }
}

/**
 * Build the chip of "none of these": a person's label with no class colour.
 * @param {string} [extra] - more classes (`is-mini` on a thumbnail).
 * @returns {HTMLElement} the chip.
 */
export function noneChip(extra = "") {
  const text = t("ui.label.none_of_these");
  return el(
    "span",
    { class: `person-chip is-none ${extra}`.trim(), title: t("ui.provenance.person", { name: text }) },
    el("span", { class: "person-glyph", "aria-hidden": "true" }, icon("person")),
    el("span", { class: "person-name", text }),
  );
}

/**
 * Build the chips of a label with several classes for a thumbnail: the first class and how many more.
 * @param {Object} image - the image.
 * @param {Map<string, {name: string, color: string}>} classes - the classes by id.
 * @returns {HTMLElement[]} the chips; none when the image has no label or no class that still exists.
 */
export function miniSetChips(image, classes) {
  if (isNoneOfThese(image)) {
    return [noneChip("is-mini")];
  }
  const items = labelClasses(image).map((id) => classes.get(id)).filter(Boolean);
  if (items.length === 0) {
    return [];
  }
  const first = personChip(items[0], { source: image.label.source, extra: "is-mini" });
  if (items.length === 1) {
    return [first];
  }
  const more = items.slice(1).map((item) => item.name).join(", ");
  return [first, el("span", { class: "set-more", title: more, "aria-hidden": "true", text: `+${items.length - 1}` })];
}

/**
 * Say every class of a label with several classes, for a screen reader and a tooltip.
 * @param {Object} image - the image.
 * @param {Map<string, {name: string}>} classes - the classes by id.
 * @returns {string} for example "Labeled by a person: sky, tree", or "none of these"; empty for one class or none.
 */
export function setText(image, classes) {
  if (isNoneOfThese(image)) {
    return t("ui.provenance.person", { name: t("ui.label.none_of_these") });
  }
  const names = labelClasses(image).map((id) => classes.get(id)?.name).filter(Boolean);
  return names.length > 1 ? t("ui.provenance.person", { name: names.join(", ") }) : "";
}
