/**
 * The Shapes tab of the Label workspace (design of issue #202, 3.4): one 28 px row per box of the image on screen,
 * with the eye (hide or show the box; Shift+click shows only the class of the row), the class (swatch and full
 * name), where it came from and the "more" menu (duplicate, delete). The eye and the menu show on hover, on focus
 * and on the selected row (always on a touch screen), so the list is not a column of buttons. Hovering a row
 * highlights its box on the image and the other way round; clicking a row selects the box. The arrow keys move
 * between rows, Enter selects the box and Delete deletes it. The class colour is only the swatch: rows are never
 * tinted. The footer says whether the image is marked complete and lists the classes marked "not here", each with a
 * remove button. The eye in the header of the tab hides or shows every shape at once (the H key does the same); that
 * state is forgotten when the next image comes.
 * @module components/shape-list
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classSwatch } from "./class-chip.js";
import { createMenu } from "./menu.js";

const SOURCE_ICON = { human: "person", corrected: "edit" };
const MENU_GAP = 4;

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
 * @param {Function} options.onDuplicate - called with the id of the box to duplicate.
 * @param {Function} options.onVisibility - called with `(hidden, isolated)` when the eyes change: the ids of the
 *   hidden boxes (a Set) and the class shown alone (an id, or null).
 * @param {Function} [options.onHideAll] - called with true when the eye of the header hides every shape, with false
 *   when they are shown again.
 * @returns {Object} the list: `element`, `update(boxes, selectedId, marks)`, `setHover(id)`, `count()`,
 *   `refresh()`, `allHidden()`, `setAllHidden(on)` and `resetView()` (every box shown again, for the next image).
 */
export function createShapeList({ classOf, describe, sizeOf, onSelect, onHover, onDelete, onPresent, onDuplicate, onVisibility, onHideAll = () => {} }) {
  let boxes = [];
  let selectedId = null;
  let hoverId = null;
  let hidden = new Set();
  let isolated = null;
  let allHidden = false;
  /** @type {{complete: boolean, absent: string[]}|null} */
  let marks = null;
  const footer = el("div", { class: "shape-footer" });
  const title = el("h3", { class: "shape-list-title", "aria-live": "polite" });
  const eyeAll = el("button", { type: "button", class: "btn btn-ghost btn-icon shape-eye-all", onclick: () => setAllHidden(!allHidden) });
  const head = el("div", { class: "shape-head" }, title, eyeAll);
  const empty = el("p", { class: "muted shape-list-empty" });
  const list = el("ul", { class: "shape-list", role: "listbox" });
  const element = el("div", { class: "shape-panel" }, head, empty, list, footer);

  /**
   * Draw the eye of the header: closed while every shape is hidden.
   */
  function paintEyeAll() {
    const label = t(allHidden ? "ui.boxes.show_all" : "ui.boxes.hide_all");
    eyeAll.setAttribute("aria-pressed", String(allHidden));
    eyeAll.setAttribute("aria-label", label);
    eyeAll.title = label;
    eyeAll.disabled = boxes.length === 0 && !allHidden;
    eyeAll.replaceChildren(icon(allHidden ? "eye_off" : "eye"));
  }

  /**
   * Hide every shape of the image, or show them again.
   * @param {boolean} on - true to hide them all.
   */
  function setAllHidden(on) {
    if (on === allHidden) {
      return;
    }
    allHidden = on;
    onHideAll(on);
    paintEyeAll();
  }

  /**
   * Tell the screen which boxes are hidden and which class is shown alone.
   */
  function showView() {
    onVisibility(new Set(hidden), isolated);
  }

  /**
   * Hide a box or show it again; with Shift, show only the class of the box (again: every class).
   * @param {Object} box - the box of the row.
   * @param {boolean} alone - true when the eye was pressed with Shift.
   */
  function toggleEye(box, alone) {
    if (alone) {
      isolated = isolated === box.class_id ? null : box.class_id;
      hidden = new Set();
    } else if (hidden.has(box.id)) {
      hidden.delete(box.id);
    } else {
      hidden.add(box.id);
    }
    showView();
    paint();
  }

  /**
   * Open the menu of a row where the button is, outside the scrolling list so that no row clips it.
   * @param {HTMLElement} wrapper - the menu of the row.
   */
  function placeMenu(wrapper) {
    const menuList = wrapper.querySelector(".menu-list");
    const anchor = wrapper.getBoundingClientRect();
    menuList.style.position = "fixed";
    menuList.style.insetInlineStart = "auto";
    menuList.style.insetInlineEnd = `${Math.round(window.innerWidth - anchor.right)}px`;
    const room = window.innerHeight - anchor.bottom;
    const above = room < menuList.offsetHeight + MENU_GAP && anchor.top > room;
    menuList.style.insetBlockStart = above ? "auto" : `${Math.round(anchor.bottom + MENU_GAP)}px`;
    menuList.style.insetBlockEnd = above ? `${Math.round(window.innerHeight - anchor.top + MENU_GAP)}px` : "auto";
  }

  /**
   * Build the eye and the "more" button of a row.
   * @param {Object} box - the box.
   * @param {string} name - the class name.
   * @param {string} tab - the tabindex of the buttons ("0" on the row that takes the focus).
   * @returns {HTMLElement[]} the eye button and the menu.
   */
  function actionsOf(box, name, tab) {
    const off = hidden.has(box.id);
    const eye = el(
      "button",
      {
        type: "button",
        class: "btn btn-ghost btn-icon shape-eye",
        tabindex: tab,
        "aria-pressed": String(off),
        "aria-label": t("ui.boxes.hide_one", { name }),
        title: t("ui.boxes.hide_hint"),
        onclick: (event) => {
          event.stopPropagation();
          toggleEye(box, event.shiftKey);
        },
      },
      icon(off ? "eye_off" : "eye"),
    );
    const more = createMenu({
      label: t("ui.boxes.more_one", { name }),
      items: [
        { label: t("ui.boxes.duplicate"), icon: "copy", onSelect: () => onDuplicate(box.id) },
        { label: t("ui.boxes.delete"), icon: "trash", danger: true, onSelect: () => onDelete(box.id) },
      ],
    });
    more.classList.add("shape-more");
    const button = more.querySelector("button");
    button.tabIndex = Number(tab);
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      placeMenu(more);
    });
    return [eye, more];
  }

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
    paintEyeAll();
    empty.hidden = boxes.length > 0;
    empty.textContent = t("ui.boxes.shapes.empty");
    list.setAttribute("aria-label", t("ui.boxes.shapes.title"));
    list.hidden = boxes.length === 0;
    list.replaceChildren(
      ...boxes.map((box, index) => {
        const item = classOf(box.class_id);
        const name = item ? item.name : box.class_id;
        const tab = box.id === selectedId || (selectedId === null && index === 0) ? "0" : "-1";
        const [eye, more] = actionsOf(box, name, tab);
        const row = el(
          "li",
          {
            class: "shape-row",
            role: "option",
            tabindex: tab,
            "aria-selected": String(box.id === selectedId),
            "aria-label": describe(box),
            "data-box": box.id,
          },
          eye,
          classSwatch(item ?? { color: "transparent" }),
          el("span", { class: "shape-name", text: name, title: `${name}, ${sizeOf(box)}` }),
          el("span", { class: "shape-source muted", title: t(`ui.boxes.source.${box.source ?? "human"}`) }, icon(SOURCE_ICON[box.source ?? "human"] ?? "check")),
          more,
        );
        row.classList.toggle("is-hovered", box.id === hoverId);
        row.classList.toggle("is-hidden", hidden.has(box.id));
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
      rows.forEach((row, index) => {
        row.setAttribute("tabindex", index === next ? "0" : "-1");
        for (const button of row.querySelectorAll(".shape-eye, .shape-more > button")) {
          button.tabIndex = index === next ? 0 : -1;
        }
      });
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
      const shown = new Set([...hidden].filter((id) => next.some((box) => box.id === id)));
      if (shown.size !== hidden.size) {
        hidden = shown;
        showView();
      }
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
    allHidden: () => allHidden,
    setAllHidden,
    /** Show every box again (the next image has other boxes). */
    resetView() {
      setAllHidden(false);
      if (hidden.size > 0 || isolated !== null) {
        hidden = new Set();
        isolated = null;
        showView();
      }
    },
    refresh() {
      paint();
      paintFooter();
    },
  };
}
