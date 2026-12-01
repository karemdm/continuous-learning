/**
 * The Shapes tab of the Label workspace (design of issue #202, 3.4): one 28 px row per box of the image on screen,
 * with the class (swatch and full name), where it came from and a delete button. Hovering a row highlights its box
 * on the image and the other way round; clicking a row selects the box. The arrow keys move between rows, Enter
 * selects the box and Delete deletes it. The class colour is only the swatch: rows are never tinted. The footer
 * says whether the image is marked complete and lists the classes marked "not here", each with a remove button.
 * @module components/shape-list
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classSwatch } from "./class-chip.js";

/**
 * Create the list.
 * @param {Object} options - how it works.
 * @param {Function} options.classOf - gives the class of an id (`{id, name, color}`), or undefined.
 * @param {Function} options.describe - gives the accessible name of a box.
 * @param {Function} options.sizeOf - gives the size of a box in pixels of the image, as text.
 * @param {Function} options.onSelect - called with the id of the box chosen in the list.
 * @param {Function} options.onHover - called with the id of the hovered row, or null.
 * @param {Function} options.onDelete - called with the id of the box to delete.
 * @param {Function} options.onPresent - called with a class id whose "not here" mark is removed.
 * @returns {Object} the list: `element`, `update(boxes, selectedId, marks)`, `setHover(id)`, `count()` and
 *   `refresh()`.
 */
export function createShapeList({ classOf, describe, sizeOf, onSelect, onHover, onDelete, onPresent }) {
  let boxes = [];
  let selectedId = null;
  let hoverId = null;
  /** @type {{complete: boolean, absent: string[]}|null} */
  let marks = null;
  const footer = el("div", { class: "shape-footer" });
  const title = el("h3", { class: "shape-list-title" });
  const empty = el("p", { class: "muted shape-list-empty" });
  const list = el("ul", { class: "shape-list", role: "listbox" });
  const element = el("div", { class: "shape-panel" }, title, empty, list, footer);

  /**
   * Draw the footer: the state of the image and the classes marked "not here".
   */
  function paintFooter() {
    footer.hidden = marks === null;
    if (marks === null) {
      return;
    }
    const absent = marks.absent.map((classId) => {
      const item = classOf(classId);
      const name = item ? item.name : classId;
      return el(
        "li",
        { class: "chip shape-absent" },
        item ? classSwatch(item) : null,
        el("span", { text: t("ui.boxes.absent.chip", { name }) }),
        el("button", { type: "button", class: "btn btn-ghost btn-icon", "aria-label": t("ui.boxes.absent.remove", { name }), title: t("ui.boxes.absent.remove", { name }), onclick: () => onPresent(classId) }, icon("close")),
      );
    });
    footer.replaceChildren(
      el("p", { class: "shape-state" }, icon(marks.complete ? "check" : "question"), el("span", { text: t(marks.complete ? "ui.boxes.footer.complete" : "ui.boxes.footer.not_complete") })),
      ...(absent.length ? [el("ul", { class: "shape-absent-list", "aria-label": t("ui.boxes.absent.title") }, ...absent)] : []),
    );
  }

  /**
   * Draw the rows again.
   */
  function paint() {
    title.textContent = t("ui.boxes.shapes.count", { count: boxes.length });
    empty.hidden = boxes.length > 0;
    empty.textContent = t("ui.boxes.shapes.empty");
    list.setAttribute("aria-label", t("ui.boxes.shapes.title"));
    list.hidden = boxes.length === 0;
    list.replaceChildren(
      ...boxes.map((box, index) => {
        const item = classOf(box.class_id);
        const row = el(
          "li",
          {
            class: "shape-row",
            role: "option",
            tabindex: box.id === selectedId || (selectedId === null && index === 0) ? "0" : "-1",
            "aria-selected": String(box.id === selectedId),
            "aria-label": describe(box),
            "data-box": box.id,
          },
          item ? classSwatch(item) : null,
          el("span", { class: "shape-name", text: item ? item.name : box.class_id, title: item ? item.name : box.class_id }),
          el("span", { class: "shape-source muted", text: t(`ui.boxes.source.${box.source ?? "human"}`) }),
          el("span", { class: "shape-size muted", text: sizeOf(box) }),
          el(
            "button",
            { type: "button", class: "btn btn-ghost btn-icon shape-delete", tabindex: "-1", "aria-label": t("ui.boxes.delete_one", { name: item ? item.name : box.class_id }), title: t("ui.boxes.delete"), onclick: (event) => { event.stopPropagation(); onDelete(box.id); } },
            icon("trash"),
          ),
        );
        row.classList.toggle("is-hovered", box.id === hoverId);
        row.addEventListener("click", () => onSelect(box.id));
        row.addEventListener("pointerenter", () => onHover(box.id));
        row.addEventListener("pointerleave", () => onHover(null));
        return row;
      }),
    );
  }

  list.addEventListener("keydown", (event) => {
    const rows = [...list.children];
    const at = rows.indexOf(document.activeElement);
    if (at === -1) {
      return;
    }
    let next = null;
    if (event.key === "ArrowDown") {
      next = Math.min(rows.length - 1, at + 1);
    } else if (event.key === "ArrowUp") {
      next = Math.max(0, at - 1);
    } else if (event.key === "Home") {
      next = 0;
    } else if (event.key === "End") {
      next = rows.length - 1;
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      event.stopPropagation();
      onSelect(rows[at].dataset.box);
      return;
    } else if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault();
      event.stopPropagation();
      onDelete(rows[at].dataset.box);
      return;
    }
    if (next !== null) {
      event.preventDefault();
      event.stopPropagation();
      rows.forEach((row, index) => row.setAttribute("tabindex", index === next ? "0" : "-1"));
      rows[next].focus();
      onHover(rows[next].dataset.box);
    }
  });

  paint();
  return {
    element,
    /**
     * Show the boxes of the image on screen.
     * @param {Object[]} next - the boxes.
     * @param {string|null} selected - the id of the selected box.
     * @param {{complete: boolean, absent: string[]}|null} [nextMarks] - the marks of the image, or null.
     */
    update(next, selected, nextMarks = null) {
      boxes = next;
      selectedId = selected;
      marks = nextMarks;
      paint();
      paintFooter();
      list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
    },
    /**
     * Highlight the row of a box (the pointer is over the box on the image).
     * @param {string|null} id - the box id.
     */
    setHover(id) {
      hoverId = id;
      for (const row of list.children) {
        row.classList.toggle("is-hovered", row.dataset.box === id);
      }
    },
    count: () => boxes.length,
    refresh() {
      paint();
      paintFooter();
    },
  };
}
