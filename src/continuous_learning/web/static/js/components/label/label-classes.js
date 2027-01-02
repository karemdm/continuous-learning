/**
 * Making a class from the class picker of the Label screen (the classification screen and the boxes screen share it).
 * @module components/label/label-classes
 */

import { api, ApiError } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { loadTypes } from "../../shell/types.js";

/**
 * Give every list on the screen the classes it has now.
 * @param {Object} s - the state of the screen: its classes and the lists that show them.
 */
function showClasses(s) {
  s.picker.setClasses([...s.classes]);
  s.queue.setClasses(s.classes);
  s.filters.setClasses(s.classes);
  s.progress.setClasses(s.classes);
}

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
  showClasses(s);
  showToast(t("ui.label.class_created", { name: made.name }), { kind: "ok" });
  return made;
}

/**
 * Add to the screen the classes that were made somewhere else (Settings, another tab) since it opened; it is read
 * again when the tab gets the focus back. A class already on the screen is left as it is.
 * @param {Object} s - the state of the screen: `project` (its id and type), its classes, `byId` and the lists.
 * @returns {Promise<void>} resolves when the lists are up to date; a refusal of the API leaves them as they were.
 */
export async function readNewClasses(s) {
  try {
    const types = await loadTypes(s.project.id);
    const made = (types.find((item) => item.id === s.project.type)?.classes ?? []).filter((item) => !s.byId.has(item.id));
    if (made.length === 0 || s.signal.aborted) {
      return;
    }
    for (const item of made) {
      s.classes.push(item);
      s.byId.set(item.id, item);
    }
    showClasses(s);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
}
