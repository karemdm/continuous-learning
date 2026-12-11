/**
 * The table of an import with classes: one row per name found (a folder or a CSV value) with its number of
 * images, and for each name what to do with it: put it in an existing class, create a new class, ignore it, or
 * import its images without a label.
 *
 * Every row has a button that says what will happen (always in words, the class colour is only decoration);
 * pressing it opens an editor under the row with the four choices. "Existing class" shows the same class
 * picker (search included) as the Label screen, so 5 classes and 300 classes behave alike; "New class" is a text
 * box. Only one editor is open at a time. With many names a filter box finds a row by name. On phones the rows
 * become cards. The table keeps the choices the person made by hand when the preview is read again (a new
 * level or column), and takes the suggestion of the server for every other name.
 * @module components/labeled-mapping
 */

import { el } from "../shell/dom.js";
import { classSwatch } from "./class-chip.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { normalize } from "../shell/search.js";
import { createClassPicker } from "./class-picker.js";

/** The choices of a name, in the order of the buttons. */
export const ACTIONS = ["existing", "new", "ignore", "unlabeled"];
/** The choices of a name of an import with boxes: a box with no class makes no sense, so there is no "no label". */
const BOX_ACTIONS = ["existing", "new", "ignore"];
/** Above this many names the filter box is shown. */
const FILTER_FROM = 20;
const CHOICE = {
  existing: "ui.labeled.choice.existing",
  new: "ui.labeled.choice.new",
  ignore: "ui.labeled.choice.ignore",
  unlabeled: "ui.labeled.choice.unlabeled",
};
const ACTION_HELP = { ignore: "ui.labeled.action_help.ignore", unlabeled: "ui.labeled.action_help.unlabeled" };

/**
 * Turn the suggestion of the server into a choice.
 * @param {{action: string, class_id: string|null, name: string|null}} suggestion - the suggestion.
 * @param {string} name - the name found (the default name of a new class).
 * @returns {{action: string, classId: string|null, newName: string}} the choice.
 */
function choiceFromSuggestion(suggestion, name) {
  return { action: suggestion.action, classId: suggestion.class_id ?? null, newName: suggestion.name ?? name };
}

/**
 * Count what the choices will do.
 * @param {Array<{name: string, images: number}>} groups - the names found.
 * @param {Map<string, {action: string, classId: string|null, newName: string}>} choices - the choice of each name.
 * @param {Array<{id: string, name: string}>} classes - the classes the project has now.
 * @param {string} [unit="images"] - what to count for each name: `images`, or `boxes` for an import with boxes.
 * @returns {{images: number, labelled: number, unlabeled: number, ignored: number, unassigned: number, created: string[]}}
 *   the images (or boxes) that get a class, the ones imported without a label, the ones ignored, the ones of a name
 *   that says "existing class" with no class picked yet (they are none of the others), and the names of the classes
 *   that will be created (once each, ignoring case; a name an existing class has is not created).
 */
export function summarize(groups, choices, classes, unit = "images") {
  const known = new Set(classes.map((item) => item.name.toLowerCase()));
  const created = new Map();
  const ids = new Set(classes.map((item) => item.id));
  const sum = { images: 0, labelled: 0, unlabeled: 0, ignored: 0, unassigned: 0 };
  for (const group of groups) {
    const choice = choices.get(group.name);
    const amount = group[unit];
    sum.images += amount;
    if (!choice || choice.action === "ignore") {
      sum.ignored += amount;
    } else if (choice.action === "unlabeled") {
      sum.unlabeled += amount;
    } else if (choice.action === "existing" && !ids.has(choice.classId)) {
      sum.unassigned += amount;
    } else {
      sum.labelled += amount;
      const name = choice.newName.trim();
      if (choice.action === "new" && name !== "" && !known.has(name.toLowerCase()) && !created.has(name.toLowerCase())) {
        created.set(name.toLowerCase(), name);
      }
    }
  }
  return { ...sum, created: [...created.values()] };
}

/**
 * Give the class a name goes to.
 * @param {{action: string, classId: string|null, newName: string}|undefined} choice - the choice of the name.
 * @param {Map<string, string>} byId - the names of the classes the project has now, by id.
 * @returns {{key: string, name: string}|null} the key of the class (names mapped to the same class, or to new classes
 *   with the same name, share it) and its name; null when the name gets no class.
 */
function targetOf(choice, byId) {
  if (!choice || (choice.action !== "existing" && choice.action !== "new")) {
    return null;
  }
  const name = choice.action === "existing" ? (byId.get(choice.classId) ?? "?") : choice.newName.trim();
  return { key: choice.action === "existing" ? `id:${choice.classId}` : `new:${name.toLowerCase()}`, name };
}

/**
 * Count the images that will get each class.
 * @param {Array<{name: string, images: number}>} groups - the names found.
 * @param {Map<string, {action: string, classId: string|null, newName: string}>} choices - the choice of each name.
 * @param {Array<{id: string, name: string}>} classes - the classes the project has now.
 * @returns {Array<{key: string, name: string, images: number}>} one item per class that gets images, in the order of
 *   the names: names mapped to the same class (or to new classes with the same name) are added up.
 */
function classTotals(groups, choices, classes) {
  const byId = new Map(classes.map((item) => [item.id, item.name]));
  const found = new Map();
  for (const group of groups) {
    const target = targetOf(choices.get(group.name), byId);
    if (target) {
      const item = found.get(target.key) ?? { ...target, images: 0 };
      item.images += group.images;
      found.set(target.key, item);
    }
  }
  return [...found.values()];
}

/**
 * Count, for an import where an image can show several classes, the images of each set of classes.
 * @param {Array<{name: string}>} groups - the names found.
 * @param {Map<string, {action: string, classId: string|null, newName: string}>} choices - the choice of each name.
 * @param {Array<{id: string, name: string}>} classes - the classes the project has now.
 * @param {Array<{names: string[], images: number}>} sets - the sets of names of the preview and their images.
 * @returns {{totals: Array<{key: string, name: string, images: number}>, sets: Array<{keys: string[], images: number}>}}
 *   the images that show each class (an image once per class) and the images of each set of classes, as the apply
 *   counts them (the set with no class holds the images of No object); an image whose every name is ignored is left
 *   out (it gets no label).
 */
function classSets(groups, choices, classes, sets) {
  const byId = new Map(classes.map((item) => [item.id, item.name]));
  const targets = new Map(groups.map((group) => [group.name, targetOf(choices.get(group.name), byId)]));
  const found = new Map();
  const merged = new Map();
  for (const item of sets) {
    const keys = [];
    for (const name of item.names) {
      const target = targets.get(name);
      if (target && !keys.includes(target.key)) {
        keys.push(target.key);
        const total = found.get(target.key) ?? { ...target, images: 0 };
        total.images += item.images;
        found.set(target.key, total);
      }
    }
    if (keys.length > 0 || item.names.length === 0) {  // no name at all: the images of No object, drawn apart
      const id = [...keys].sort().join("\n");
      const entry = merged.get(id) ?? { keys, images: 0 };
      entry.images += item.images;
      merged.set(id, entry);
    }
  }
  const order = groups.map((group) => targets.get(group.name)?.key);
  const totals = [...found.values()].sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key));
  return { totals, sets: [...merged.values()] };
}

/**
 * Build the body of a request from the choices.
 * @param {Array<{name: string}>} groups - the names found.
 * @param {Map<string, {action: string, classId: string|null, newName: string}>} choices - the choice of each name.
 * @returns {Array<{name: string, action: string, class_id?: string, new_name?: string}>} the choices as the API takes them.
 */
function choicesBody(groups, choices) {
  return groups.map((group) => {
    const choice = choices.get(group.name) ?? { action: "ignore", classId: null, newName: group.name };
    const body = { name: group.name, action: choice.action };
    if (choice.action === "existing") {
      body.class_id = choice.classId;
    } else if (choice.action === "new") {
      body.new_name = choice.newName;
    }
    return body;
  });
}

/**
 * Say what a choice does, in words.
 * @param {{action: string, classId: string|null, newName: string}} choice - the choice.
 * @param {Map<string, {id: string, name: string, color: string}>} byId - the classes by id.
 * @returns {string} for example "Existing class: Crack" or "Ignore (not imported)".
 */
function describe(choice, byId) {
  switch (choice.action) {
    case "existing":
      return t("ui.labeled.map.existing", { name: byId.get(choice.classId)?.name ?? "?" });
    case "new":
      return t("ui.labeled.map.new", { name: choice.newName });
    case "unlabeled":
      return t("ui.labeled.map.unlabeled");
    default:
      return t("ui.labeled.map.ignore");
  }
}

/**
 * Create the table.
 * @param {Object} options - how it works.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {Function} options.onChange - called after any choice changes.
 * @param {boolean} [options.boxes=false] - the table of an import with boxes: a column with the number of boxes of each
 *   name instead of the masks, no "no label" choice, and `summary()` counts boxes.
 * @param {string} [options.unit="boxes"] - with `boxes`, what the column counts: `boxes`, or `shapes` for an import
 *   with polygons and masks (a name the names file does not have is then marked unknown).
 * @returns {Object} the table: `element`, `setGroups(groups)`, `choices()`, `summary()`, `classTotals()`,
 *   `classSets(sets)`, `groups()` and `refresh()`.
 */
export function createMappingTable({ classes, onChange, boxes = false, unit = "boxes" }) {
  const actions = boxes ? BOX_ACTIONS : ACTIONS;
  const counted = boxes ? unit : "masks";  // the third column
  let groups = [];
  /** @type {Map<string, {action: string, classId: string|null, newName: string}>} */
  let choices = new Map();
  const touched = new Set();
  const rows = new Map();
  let openName = null;
  let query = "";
  const byId = new Map(classes.map((item) => [item.id, item]));

  const filter = el("input", { type: "search", class: "input map-filter", autocomplete: "off", spellcheck: "false" });
  const head = el("tr", {}, ...["name", "images", counted, "class"].map((key) => el("th", { scope: "col", "data-col": key })));
  const body = el("tbody");
  const empty = el("p", { class: "muted", hidden: true });
  const table = el("table", { class: "table map-table" }, el("thead", {}, head), body);
  const element = el("div", { class: "map" }, el("div", { class: "map-tools" }, filter), el("div", { class: "table-frame map-scroll" }, table), empty);

  /**
   * Write the texts of the header and the filter.
   */
  function paintHead() {
    const labels = {
      name: t("ui.labeled.col.name"),
      images: t("ui.labeled.col.images"),
      masks: t("ui.labeled.col.masks"),
      boxes: t("ui.boximport.col.boxes"),
      shapes: t("ui.shapeimport.col.shapes"),
      class: t("ui.labeled.col.class"),
    };
    for (const cell of head.children) {
      cell.textContent = labels[cell.dataset.col];
      cell.hidden = cell.dataset.col === "masks" && !groups.some((group) => group.masks > 0);
    }
    filter.hidden = groups.length <= FILTER_FROM;
    filter.setAttribute("placeholder", t("ui.labeled.filter"));
    filter.setAttribute("aria-label", t("ui.labeled.filter"));
  }

  /**
   * Change the choice of a name by hand.
   * @param {string} name - the name found.
   * @param {Object} next - the new choice.
   */
  function choose(name, next) {
    choices.set(name, next);
    touched.add(name);
    onChange();
  }

  /**
   * Build the editor under a row.
   * @param {{name: string, label: string}} group - the name.
   * @returns {HTMLElement} the content of the editor.
   */
  function buildEditor(group) {
    const choice = choices.get(group.name);
    const buttons = actions.map((action) =>
      el("button", {
        type: "button",
        class: "chip",
        "aria-pressed": String(choice.action === action),
        text: t(CHOICE[action]),
        onclick: () => {
          const next = { ...choice, action };
          if (action === "existing" && !byId.has(next.classId)) {
            next.classId = null;
          }
          choose(group.name, next);
          paintRow(group.name);
          if (action === "ignore" || action === "unlabeled") {
            openName = null;
            paintRow(group.name);
          }
        },
      }),
    );
    const detail = el("div", { class: "map-detail" });
    if (choice.action === "existing") {
      if (classes.length === 0) {
        detail.append(el("p", { class: "muted", text: t("ui.labeled.no_classes") }));
      } else {
        const picker = createClassPicker({
          classes,
          numbered: false,
          currentId: choice.classId,
          describe: (item) => t("ui.labeled.map.existing", { name: item.name }),
          onPick: (item) => {
            choose(group.name, { ...choices.get(group.name), action: "existing", classId: item.id });
            openName = null;
            paintRow(group.name);
          },
        });
        detail.append(picker.element);
      }
    } else if (choice.action === "new") {
      const id = `map-new-${rows.size}-${group.name.length}`;
      const input = el("input", { type: "text", class: "input", id, value: choice.newName, autocomplete: "off", spellcheck: "false" });
      input.addEventListener("input", () => {
        choose(group.name, { ...choices.get(group.name), newName: input.value });
        const mapButton = rows.get(group.name)?.button;
        if (mapButton) {
          mapButton.firstElementChild.nextSibling.textContent = describe(choices.get(group.name), byId);
        }
      });
      detail.append(el("label", { class: "field-label", for: id, text: t("ui.labeled.new_name") }), input, el("p", { class: "muted", text: t("ui.labeled.new_help") }));
    } else {
      detail.append(el("p", { class: "muted", text: t(ACTION_HELP[choice.action]) }));
    }
    return el("div", { class: "map-editor-box" }, el("div", { class: "chips", role: "group", "aria-label": t("ui.labeled.choice.label", { name: group.name }) }, ...buttons), detail);
  }

  /**
   * Draw (or draw again) the row of a name and its editor.
   * @param {string} name - the name found.
   */
  function paintRow(name) {
    const group = groups.find((item) => item.name === name);
    const entry = rows.get(name);
    if (!group || !entry) {
      return;
    }
    const choice = choices.get(name);
    const shown = openName === name;
    const chosen = choice.action === "existing" ? byId.get(choice.classId) : null;
    const button = el(
      "button",
      { type: "button", class: `btn btn-secondary map-button map-${choice.action}`, "aria-expanded": String(shown), "aria-controls": entry.editor.id, style: chosen ? `--c: ${chosen.color}` : null, onclick: () => toggle(name) },
      chosen ? classSwatch(chosen) : el("span", { class: "map-mark", "aria-hidden": "true" }, icon(choice.action === "new" ? "plus" : choice.action === "ignore" ? "close" : "image")),
      document.createTextNode(describe(choice, byId)),
      icon(shown ? "up" : "down"),
    );
    entry.button = button;
    entry.cell.replaceChildren(button);
    entry.editor.hidden = !shown;
    entry.editor.firstElementChild.replaceChildren(...(shown ? [buildEditor(group)] : []));
    entry.row.dataset.open = String(shown);
  }

  /**
   * Open the editor of a name (closing the one that was open), or close it.
   * @param {string} name - the name found.
   */
  function toggle(name) {
    const before = openName;
    openName = before === name ? null : name;
    if (before) {
      paintRow(before);
    }
    paintRow(name);
    if (openName) {
      rows.get(name).editor.querySelector(".picker-input, input.input")?.focus();
    }
  }

  /**
   * Show only the rows whose name has the typed text.
   */
  function applyFilter() {
    const needle = normalize(query);
    let shown = 0;
    for (const group of groups) {
      const entry = rows.get(group.name);
      const match = needle === "" || normalize(group.name).includes(needle);
      entry.row.hidden = !match;
      entry.editor.hidden = !match || openName !== group.name;
      shown += match ? 1 : 0;
    }
    empty.hidden = shown > 0 || groups.length === 0;
    empty.textContent = t("ui.labeled.filter_none", { query });
  }

  filter.addEventListener("input", () => {
    query = filter.value;
    applyFilter();
  });

  return {
    element,
    /**
     * Show the names of a preview. A name the person already decided about keeps its choice.
     * @param {Array<Object>} next - the groups of the preview (`name`, `images`, `masks`, `example`, `suggestion`).
     */
    setGroups(next) {
      const kept = choices;
      groups = next;
      choices = new Map();
      rows.clear();
      openName = null;
      const names = new Set(next.map((group) => group.name));
      for (const name of [...touched]) {
        if (!names.has(name)) {
          touched.delete(name);
        }
      }
      body.replaceChildren();
      for (const group of next) {
        const previous = touched.has(group.name) ? kept.get(group.name) : null;
        choices.set(group.name, previous ?? choiceFromSuggestion(group.suggestion, group.label));
        const cell = el("td", { "data-label": t("ui.labeled.col.class"), class: "map-class" });
        const editor = el("tr", { class: "map-editor", hidden: true, id: `map-editor-${rows.size}` }, el("td", { colspan: "4" }));
        const row = el(
          "tr",
          { class: "map-row" },
          el("th", { scope: "row", class: "map-name", "data-label": t("ui.labeled.col.name") }, el("code", { text: group.name }), group.known === false ? el("span", { class: "muted map-example", text: t("ui.shapeimport.unknown_tag") }) : null, group.example ? el("span", { class: "muted map-example", text: t("ui.labeled.example", { file: group.example }) }) : null),
          el("td", { class: "map-num", "data-label": t("ui.labeled.col.images"), text: formatNumber(group.images) }),
          boxes
            ? el("td", { class: "map-num", "data-label": t(counted === "shapes" ? "ui.shapeimport.col.shapes" : "ui.boximport.col.boxes"), text: formatNumber(group[counted]) })
            : group.masks > 0 || next.some((item) => item.masks > 0)
              ? el("td", { class: "map-num", "data-label": t("ui.labeled.col.masks"), text: formatNumber(group.masks) })
              : null,
          cell,
        );
        rows.set(group.name, { row, editor, cell, button: null });
        body.append(row, editor);
        paintRow(group.name);
      }
      paintHead();
      applyFilter();
      onChange();
    },
    choices: () => choicesBody(groups, choices),
    groups: () => groups,
    summary: () => summarize(groups, choices, classes, boxes ? counted : "images"),
    classTotals: () => classTotals(groups, choices, classes),
    classSets: (sets) => classSets(groups, choices, classes, sets),
    /**
     * Write the texts again (after a language change).
     */
    refresh() {
      paintHead();
      for (const group of groups) {
        paintRow(group.name);
      }
      applyFilter();
    },
  };
}
