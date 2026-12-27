/**
 * The chip of a box or a shape on the image: its class name, its place in the Boxes or Shapes list ("#2")
 * and its source, in the class colour. The place is the one the list and the geometry issues use, so
 * "person #2" on the image is the "person #2" of the list.
 * @module components/shapes/shape-chip
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { onColor } from "../class-chip.js";

const SOURCE_ICON = { human: "person", corrected: "edit" };

/**
 * Build the chip of a box or a shape.
 * @param {{name: string, color: string}|undefined} item - its class (undefined when the class is gone).
 * @param {{class_id: string, source?: string}} shape - the box or the shape.
 * @param {number} number - its place in the list, from 1 (0 or less: not in the list, no number).
 * @returns {HTMLElement} the chip.
 */
export function shapeChip(item, shape, number) {
  const color = item ? item.color : "#808080";
  const name = item ? item.name : shape.class_id;
  const place = number > 0 ? t("ui.boxes.shapes.number", { number }) : "";
  return el(
    "span",
    {
      class: "box-chip",
      style: `--c: ${color}; --on-c: ${onColor(color)}`,
      title: [name, place].filter(Boolean).join(" "),
    },
    el("span", { class: "box-chip-name", text: name }),
    place === "" ? null : el("span", { class: "box-chip-number", text: place }),
    el("span", { class: "box-chip-source" }, icon(SOURCE_ICON[shape.source] ?? "check")),
  );
}
