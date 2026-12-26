/**
 * The rules a form checks before it sends (the same rules as the server, so an answer that would be a 4xx is
 * never asked for). The server still checks everything; these only spare the request and say why, under the
 * field, while the button that sends is disabled.
 *
 * The name and description checks return the error code the server would give (`name_empty`, `name_too_long`,
 * `text_too_long`) and its parameters, so the text is the server's text (`codeText`), or null when the value is
 * fine.
 * @module shell/field-rules
 */

/** The longest project or class name, in characters (the server's `NAME_MAX`). */
const NAME_MAX = 80;
/** The longest project description, in characters (the server's `DESCRIPTION_MAX`). */
export const DESCRIPTION_MAX = 500;

/**
 * Count characters the way the server does (code points, not UTF-16 units).
 * @param {string} text - the text.
 * @returns {number} the number of characters.
 */
function charCount(text) {
  return [...text].length;
}

/**
 * Check a name as the server does: trimmed, not empty, at most `NAME_MAX` characters.
 * @param {string} text - the name as typed.
 * @returns {{code: string, params: Object}|null} the problem, or null when the name is fine.
 */
export function nameProblem(text) {
  const name = text.normalize("NFC").trim();
  if (name === "") {
    return { code: "name_empty", params: {} };
  }
  const length = charCount(name);
  return length > NAME_MAX ? { code: "name_too_long", params: { length, max: NAME_MAX } } : null;
}

/**
 * Give the key that tells two names apart as the server does: trimmed, normalised and without upper and lower case.
 * @param {string} text - a name.
 * @returns {string} the key.
 */
export function nameKey(text) {
  return text.normalize("NFC").trim().toLocaleLowerCase().normalize("NFC");
}

/**
 * Build the check of a new name: the rules of `nameProblem`, then whether another project already has it.
 * @param {Set<string>} taken - the keys (`nameKey`) of the names in use; the caller may add to it later.
 * @returns {(text: string) => ({code: string, params: Object}|null)} the check.
 */
export function freeNameRule(taken) {
  return (text) => nameProblem(text) ?? (taken.has(nameKey(text)) ? { code: "name_taken", params: { name: text.trim() } } : null);
}

/**
 * Propose a name nobody uses: `<name> (2)`, `(3)`, ... (the name is cut to leave room for the number).
 * @param {string} base - the name that is taken.
 * @param {Set<string>} taken - the keys (`nameKey`) of the names in use.
 * @returns {string} a name that fits `NAME_MAX` and is not in `taken`.
 */
export function suggestName(base, taken) {
  const clean = base.normalize("NFC").trim();
  for (let number = 2; ; number += 1) {
    const suffix = ` (${number})`;
    const name = [...clean].slice(0, NAME_MAX - suffix.length).join("").trimEnd() + suffix;
    if (!taken.has(nameKey(name))) {
      return name;
    }
  }
}

/**
 * Check a description as the server does: trimmed, at most `DESCRIPTION_MAX` characters.
 * @param {string} text - the description as typed.
 * @returns {{code: string, params: Object}|null} the problem, or null when the description is fine.
 */
export function descriptionProblem(text) {
  const length = charCount(text.trim());
  return length > DESCRIPTION_MAX ? { code: "text_too_long", params: { length, max: DESCRIPTION_MAX } } : null;
}

/**
 * Tell whether a folder path is empty once trimmed (the server checks the rest of the path).
 * @param {string} text - the path as typed.
 * @returns {boolean} true when nothing was typed.
 */
export function isBlankPath(text) {
  return text.trim() === "";
}
