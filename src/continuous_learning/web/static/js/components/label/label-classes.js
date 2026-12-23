/**
 * Making a class from the class picker of the Label screen (the classification screen and the boxes screen share it).
 * @module components/label/label-classes
 */

import { api } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";

/**
 * Make a class from a name typed in the picker and add it to every list on the screen.
 * @param {Object} s - the state of the screen: its classes, `byId` and the lists that show them.
 * @param {string} name - the name typed.
 * @returns {Promise<Object>} resolves with the new class; rejects with the refusal of the API.
 */
export async function addClass(s, name) {
  const made = await api(`${s.base}/classes`, { method: "POST", body: { name }, quiet: true });
  s.classes.push(made);
  s.byId.set(made.id, made);
  s.picker.setClasses([...s.classes]);
  s.queue.setClasses(s.classes);
  s.filters.setClasses(s.classes);
  s.progress.setClasses(s.classes);
  showToast(t("ui.label.class_created", { name: made.name }), { kind: "ok" });
  return made;
}
