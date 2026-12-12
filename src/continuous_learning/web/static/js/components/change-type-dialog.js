/**
 * Change type: another annotation type takes the place of one chosen by mistake.
 *
 * Only a type that holds no work can change (no label, reference, suggestion or model version: `changeable` of
 * the API). For a type that holds work the dialog says why and points to a new project with the same images.
 * The classes stay; the anomaly type adds its Normal class and leaves it behind when it changes.
 * @module components/change-type-dialog
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { ANOMALY, chooseType, loadCatalogue, loadTypes, typePath } from "../shell/types.js";

/**
 * Build the choice of the type that changes: a list when the project has more than one type, else its name.
 * @param {Array<{id: string}>} own - the types of the project.
 * @param {string} current - the type shown first.
 * @returns {{row: HTMLElement, value: Function}} the row and a function that reads the chosen type.
 */
function fromChoice(own, current) {
  const label = el("span", { class: "field-label", id: "ct-from-label", text: t("ui.project.change_type.from") });
  if (own.length === 1) {
    const only = own[0].id;
    return { row: el("p", { class: "field" }, label, el("strong", { text: t(`ui.type.${only}.chip`) })), value: () => only };
  }
  const select = el("select", { id: "ct-from", class: "input", "aria-labelledby": label.id });
  for (const item of own) {
    select.append(el("option", { value: item.id, text: t(`ui.type.${item.id}.chip`), selected: item.id === current }));
  }
  return { row: el("div", { class: "field" }, label, select), value: () => select.value };
}

/**
 * Build the cards of the types that can take the place: available and not in the project yet.
 * @param {Array<{id: string, available: boolean}>} targets - the types to offer.
 * @returns {HTMLElement} the fieldset (a sentence when there is none).
 */
function toChoice(targets) {
  const cards = el("fieldset", { class: "type-cards" }, el("legend", { class: "field-label", text: t("ui.project.change_type.to") }));
  if (targets.length === 0) {
    cards.append(el("p", { class: "muted", text: t("ui.project.change_type.none") }));
  }
  for (const item of targets) {
    cards.append(
      el(
        "label",
        { class: "type-card" },
        el("input", { type: "radio", name: "ct-type", value: item.id, "aria-labelledby": `ct-type-${item.id}-title` }),
        el(
          "span",
          { class: "type-text" },
          el("strong", { id: `ct-type-${item.id}-title`, text: t(`ui.type.${item.id}.title`) }),
          el("span", { class: "muted", text: t(`ui.type.${item.id}.hint`) }),
        ),
      ),
    );
  }
  return cards;
}

/**
 * Write what changing the type does to the classes, for the chosen pair of types.
 * @param {string} from - the type that changes.
 * @param {string} to - the type that takes its place ("" while none is chosen).
 * @returns {string[]} the sentences.
 */
export function classNotes(from, to) {
  const notes = [t("ui.project.change_type.classes")];
  if (from === ANOMALY) {
    notes.push(t("ui.project.change_type.from_anomaly"));
  }
  if (to === ANOMALY) {
    notes.push(t("ui.project.change_type.to_anomaly"));
  }
  return notes;
}

/**
 * Read the types of the project and the catalogue; a failure shows its text and gives null.
 * @param {string} projectId - the project id.
 * @returns {Promise<{own: Object[], catalogue: Object[]}|null>} what the dialog needs.
 */
async function readTypes(projectId) {
  try {
    const [own, catalogue] = await Promise.all([loadTypes(projectId), loadCatalogue()]);
    return { own, catalogue };
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
    return null;
  }
}

/**
 * Show whether the chosen type can change and what happens to its classes, and enable the button.
 * @param {Object} s - the state of the dialog (see `changeTypeDialog`).
 */
function update(s) {
  const type = s.from.value();
  const blocked = s.own.find((item) => item.id === type)?.changeable === false;
  s.reason.textContent = blocked ? codeText("type_not_empty", { type: t(`ui.type.${type}.chip`) }) : "";
  for (const input of s.body.querySelectorAll('input[name="ct-type"]')) {
    input.disabled = blocked;
  }
  s.notes.replaceChildren(...(blocked ? [] : classNotes(type, chosen(s)).map((text) => el("p", { text }))));
  if (s.submit) {
    s.submit.disabled = blocked || chosen(s) === "";
  }
}

/**
 * Read the type chosen to take the place.
 * @param {Object} s - the state of the dialog.
 * @returns {string} the type id, "" while none is chosen.
 */
function chosen(s) {
  return s.body.querySelector('input[name="ct-type"]:checked')?.value ?? "";
}

/**
 * Send the change.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused it.
 */
async function change(s) {
  const target = chosen(s);
  try {
    await api(`${typePath(s.project.id, s.from.value())}/change`, { method: "POST", quiet: true, body: { type: target } });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.reason.textContent = errorText(error);
    return false;
  }
  chooseType(s.project.id, target);
  showToast(t("ui.project.change_type.done", { type: t(`ui.type.${target}.chip`) }));
  window.setTimeout(() => s.onChanged(target), 0);
  return undefined;
}

/**
 * Open the Change type dialog.
 * @param {{id: string}} project - the project.
 * @param {string} current - the type to change first (the one the person works on).
 * @param {Function} onChanged - called with the new type id after the dialog closed.
 * @returns {Promise<void>} resolves when the dialog is open.
 */
export async function changeTypeDialog(project, current, onChanged) {
  const read = await readTypes(project.id);
  if (!read) {
    return;
  }
  const owned = new Set(read.own.map((item) => item.id));
  const from = fromChoice(read.own, current);
  const reason = el("p", { class: "field-error", role: "alert", id: "ct-reason" });
  const notes = el("div", { class: "muted ct-notes" });
  const targets = read.catalogue.filter((item) => item.available && !owned.has(item.id));
  const body = el("div", { class: "form" }, from.row, reason, toChoice(targets), notes);
  const s = { project, own: read.own, from, reason, notes, body, submit: null, onChanged };
  body.addEventListener("change", () => update(s));
  const dialog = openDialog({
    title: t("ui.project.change_type.title"),
    body,
    initialFocus: read.own.length > 1 ? "#ct-from" : 'input[name="ct-type"]',
    actions: [{ label: t("ui.project.change_type.apply"), kind: "primary", onClick: () => change(s) }],
  });
  s.submit = dialog.element.querySelector(".dialog-foot .btn-primary");
  update(s);
}
