/**
 * The warning about a system folder or the root of a drive.
 *
 * The server refuses such a folder once (`folder_is_system`, `folder_is_drive_root`) and says why in the
 * text of the error; the person who presses the button again for the same path goes on (`confirmed: true`).
 * Changing the path asks again.
 * @module shell/folder-warning
 */

const WARNING_CODES = ["folder_is_system", "folder_is_drive_root"];

/**
 * Record the warning an error carries.
 * @param {{warned: string|null}} memory - the memory of the dialog.
 * @param {{code: string}} failure - the error.
 * @param {string} path - the path the person sent.
 * @returns {boolean} true when the error was a warning.
 */
function noteWarning(memory, failure, path) {
  const isWarning = WARNING_CODES.includes(failure.code);
  if (isWarning) {
    memory.warned = path;
  }
  return isWarning;
}

/**
 * Create the memory of one dialog.
 * @returns {{confirmed: Function, note: Function}} `confirmed(path)` tells whether this path was already
 *   warned about; `note(failure, path)` records the warning an error carries and says whether it was one.
 */
export function createFolderWarning() {
  const memory = { warned: null };
  return {
    confirmed: (path) => memory.warned === path,
    note: (failure, path) => noteWarning(memory, failure, path),
  };
}
