/**
 * The history of the label of an image, as lines for the Info tab: each class the image had, what replaced it
 * (another class or nothing), when, and how (clicked, with a key, a suggestion accepted or corrected, in a batch,
 * imported, undone). It reads the `history` the label API returns (oldest first) and gives the lines newest first.
 * @module components/label/label-history
 */

import { formatDate } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";

/** The ways a change can be made that have a text (`ui.label.via.<via>`). */
const VIAS = ["click", "key", "accept", "correct", "reject", "undo", "batch", "import"];

/**
 * Say how a change was made.
 * @param {string|null|undefined} via - the `via` of the change.
 * @returns {string} the translated words ("with a key", "in a batch", ...); "by a person" when not known.
 */
function viaText(via) {
  return t(`ui.label.via.${VIAS.includes(via) ? via : "unknown"}`);
}

/**
 * Build the lines of the history of a label.
 * @param {{classId: string|null, at: string|null, history?: Object[]}|null|undefined} label - the label as the session
 *   keeps it (its current class and when it was set, and the classes it had before).
 * @param {Map<string, {name: string}>} classes - the classes by id (a class that is gone shows its id).
 * @returns {string[]} one line per replaced class and per rejection (and its Forget), newest first: "Hail to Snow,
 *   1 Dec 2026, 10:00, with a key", "Rejected Snow, 2 Dec 2026, 09:00"; empty when the label never changed.
 */
export function historyLines(label, classes) {
  const items = label?.history ?? [];
  const name = (classId) => (classId ? (classes.get(classId)?.name ?? classId) : t("ui.label.history.none"));
  const dated = [];
  for (const item of label?.rejected ?? []) {
    const rejected = item.kind === "none" ? t("ui.label.none_of_these") : name(item.class_id);
    if (item.at) {
      dated.push({ at: item.at, text: t("ui.label.history.rejected", { name: rejected, when: formatDate(item.at) }) });
    }
    if (item.forgotten_at) {
      dated.push({ at: item.forgotten_at, text: t("ui.label.history.forgot", { name: rejected, when: formatDate(item.forgotten_at) }) });
    }
  }
  const changes = items
    .map((item, index) => {
      const next = items[index + 1];
      let to = null;
      if (next && next.at === item.replaced_at) {
        to = next.class;
      } else if (!next && label.at === item.replaced_at) {
        to = label.classId;
      }
      return { at: item.replaced_at ?? "", text: t("ui.label.history.item", { from: name(item.class), to: name(to), when: formatDate(item.replaced_at), how: viaText(item.replaced_via) }) };
    });
  return [...changes, ...dated]
    .sort((first, second) => (first.at < second.at ? -1 : first.at > second.at ? 1 : 0))
    .map((line) => line.text)
    .reverse();
}
