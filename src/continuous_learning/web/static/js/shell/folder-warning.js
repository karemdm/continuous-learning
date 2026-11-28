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
 * Create the memory of one dialog.
 * @returns {{confirmed: Function, note: Function}} `confirmed(path)` tells whether this path was already
 *   warned about; `note(failure, path)` records the warning an error carries and says whether it was one.
 */
export function createFolderWarning() {
  let warned = null;
  return {
    confirmed: (path) => warned === path,
    note: (failure, path) => {
      const isWarning = WARNING_CODES.includes(failure.code);
      if (isWarning) {
        warned = path;
      }
      return isWarning;
    },
  };
}
