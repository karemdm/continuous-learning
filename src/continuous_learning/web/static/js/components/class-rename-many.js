/**
 * Rename several classes at once: the person pastes one name per line, in the order of the classes, and sees what
 * each class becomes before anything is saved (a YOLO import without a names file leaves the classes numbered).
 * @module components/class-rename-many
 */

import { api, codeText, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { nameKey, nameProblem } from "../shell/field-rules.js";
import { t } from "../shell/i18n.js";

/**
 * Work out what a list of names does to the classes: line N names class N; a blank line, and the reserved class,
 * keep their name.
 * @param {Array<{id: string, name: string, reserved?: boolean}>} classes - the classes in order.
 * @param {string} text - the names as pasted, one per line.
 * @returns {{rows: Array<{item: Object, name: string, change: boolean, problem: Object|null}>, extra: number}} what
 *   each class becomes, with the refusal the server would give (empty, too long, or the same as another class), and
 *   the lines left over after the last class.
 */
export function planRenames(classes, text) {
  const lines = text.split(/\r?\n/);
  const rows = classes.map((item, index) => {
    const typed = (lines[index] ?? "").normalize("NFC").trim();
    const name = typed === "" || item.reserved ? item.name : typed;
    return { item, name, change: name !== item.name, problem: item.reserved ? null : nameProblem(name) };
  });
  const seen = new Map();
  for (const row of rows) {
    seen.set(nameKey(row.name), (seen.get(nameKey(row.name)) ?? 0) + 1);
  }
  for (const row of rows) {
    if (row.change && row.problem === null && seen.get(nameKey(row.name)) > 1) {
      row.problem = { code: "name_taken", params: { name: row.name } };
    }
  }
  return { rows, extra: lines.slice(classes.length).filter((line) => line.trim() !== "").length };
}

/**
 * Save all the new names in one request, so a swap or a chain of renames is not blocked by a name still in use.
 * @param {string} base - the route of the classes of the type.
 * @param {Array<{item: Object, name: string}>} changed - the classes to rename.
 * @param {Function} onSaved - called with each class as saved.
 * @returns {Promise<void>} resolves when every name is saved; rejects with the error that stopped it.
 */
async function saveRenames(base, changed, onSaved) {
  const names = Object.fromEntries(changed.map((row) => [row.item.id, row.name]));
  const saved = await api(`${base}/names`, { method: "PUT", quiet: true, body: { names } });
  saved.filter((item) => item.id in names).forEach(onSaved);
}

/**
 * Draw the preview: the number, the current name and the new one of the classes that change, are refused or are fixed.
 * @param {HTMLElement} host - the list to fill.
 * @param {{rows: Object[], extra: number}} plan - see `planRenames`.
 */
function drawPreview(host, plan) {
  host.replaceChildren(
    ...plan.rows.map((row, index) => [row, index]).filter(([row]) => row.change || row.problem || row.item.reserved).map(([row, index]) => {
      const note = row.item.reserved ? t("ui.class.rename_many.kept") : row.problem ? codeText(row.problem.code, row.problem.params) : "";
      return el(
        "li",
        { class: row.problem ? "rename-row is-invalid" : row.change ? "rename-row is-changed" : "rename-row" },
        el("span", { class: "rename-number", text: `${index + 1}.` }),
        el("span", { class: "rename-old", text: row.item.name }),
        el("span", { class: "rename-new", text: row.change ? `→ ${row.name}` : "" }),
        note ? el("span", { class: row.problem ? "field-error" : "muted", text: note }) : null,
      );
    }),
  );
}

/**
 * Read the pasted names again and draw the preview.
 * @param {Object} d - the dialog: the elements, the classes (`classes`) and the plan (`plan`, `ready`); the button
 *   (`apply`) is on only when a name changes and none is refused.
 */
function refresh(d) {
  const plan = planRenames(d.classes, d.field.value);
  const changes = plan.rows.filter((row) => row.change).length;
  drawPreview(d.preview, plan);
  d.summary.textContent = plan.extra > 0 ? t("ui.class.rename_many.extra", { count: plan.extra }) : t("ui.class.rename_many.summary", { count: changes });
  const refused = plan.rows.some((row) => row.problem !== null);
  d.error.textContent = refused ? t("ui.class.rename_many.fix") : "";
  Object.assign(d, { plan, ready: plan.extra === 0 && changes > 0 && !refused });
  if (d.apply) {
    d.apply.disabled = !d.ready;
  }
}

/**
 * Save what the preview shows.
 * @param {Object} d - the dialog (see `refresh`), with the route of the classes (`base`) and `onSaved`.
 * @returns {Promise<false|undefined>} false keeps the dialog open: a name was refused.
 */
async function apply(d) {
  try {
    await saveRenames(d.base, d.plan.rows.filter((row) => row.change), d.onSaved);
  } catch (failure) {
    d.error.textContent = errorText(failure);
    return false;
  }
  return undefined;
}

/**
 * Open the dialog that renames several classes from a pasted list.
 * @param {{base: string, classes: Array<{id: string, name: string, reserved?: boolean}>}} s - the state of the panel:
 *   the route of the classes and the classes in order.
 * @param {Function} onSaved - called with each class as saved (the panel draws it).
 */
export function renameManyDialog(s, onSaved) {
  const d = { base: s.base, classes: s.classes, onSaved, plan: null, ready: false };
  d.field = el("textarea", { class: "input rename-field", id: "rename-many", rows: "8", spellcheck: "false", oninput: () => refresh(d) });
  d.field.value = s.classes.map((item) => item.name).join("\n");
  d.preview = el("ul", { class: "rename-preview", "aria-live": "polite" });
  d.summary = el("p", { class: "muted" });
  d.error = el("p", { class: "field-error", role: "alert" });
  refresh(d);
  const dialog = openDialog({
    title: t("ui.class.rename_many.title"),
    body: el(
      "div",
      { class: "form" },
      el("p", { class: "muted", text: t("ui.class.rename_many.help") }),
      el("label", { class: "field-label", for: "rename-many", text: t("ui.class.rename_many.label") }),
      d.field,
      d.summary,
      d.preview,
      d.error,
    ),
    actions: [{ label: t("ui.class.rename_many.apply"), kind: "primary", onClick: () => apply(d) }],
    initialFocus: "#rename-many",
  });
  d.apply = dialog.element.querySelector(".dialog-foot .btn-primary");
  d.apply.disabled = true;
  d.field.setSelectionRange(0, 0);  // the focus puts the cursor at the end: show line 1 first
  d.field.scrollTop = 0;
}
