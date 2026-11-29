/**
 * Send files to the API as `multipart/form-data` with progress and cancel.
 *
 * `fetch` cannot report how many bytes of the body were sent, so this uses `XMLHttpRequest`, which can. The
 * answers are read like `api()` reads them, so an error becomes the same `ApiError`.
 * @module shell/upload
 */

import { ApiError } from "./api.js";
import { currentLanguage, t } from "./i18n.js";

/**
 * Send files.
 * @param {string} path - the address, for example "/api/projects/p1/images/upload".
 * @param {File[]} files - the files; each one is a `files` part of the form.
 * @param {Object} [options] - how to send.
 * @param {Function} [options.onProgress] - called with `(sentBytes, totalBytes)` while the body goes out.
 * @param {AbortSignal} [options.signal] - aborting it cancels the request.
 * @param {string[]} [options.paths] - the relative path of each file; each one is a `paths` part, in order.
 * @param {Object<string, string|number|boolean|null>} [options.fields] - other form fields, for example
 *   `{detect_masks: true}`; a field that is null or undefined is not sent.
 * @returns {Promise<Object>} the JSON answer (the queued job).
 * @throws {ApiError} when the server answers with an error, cannot be reached (status 0) or the send was
 *   aborted (code "aborted").
 */
export function postFiles(path, files, { onProgress, signal, paths = [], fields = {} } = {}) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    for (const file of files) {
      form.append("files", file, file.name);
    }
    for (const relative of paths) {
      form.append("paths", relative);
    }
    for (const [name, value] of Object.entries(fields)) {
      if (value !== null && value !== undefined) {
        form.append(name, String(value));
      }
    }
    const request = new XMLHttpRequest();
    request.open("POST", path);
    request.setRequestHeader("Accept", "application/json");
    request.setRequestHeader("Accept-Language", currentLanguage());
    request.upload.addEventListener("progress", (event) => onProgress?.(event.loaded, event.total));
    request.addEventListener("load", () => {
      let data = {};
      try {
        data = JSON.parse(request.responseText);
      } catch (error) {
        /* an answer that is not JSON is reported by its status below */
      }
      if (request.status >= 200 && request.status < 300) {
        resolve(data);
      } else {
        reject(new ApiError(request.status, data.code ?? "unknown", data.params ?? { code: String(request.status) }, data.detail ?? ""));
      }
    });
    request.addEventListener("error", () => reject(new ApiError(0, "network", {}, t("ui.error.network"))));
    request.addEventListener("abort", () => reject(new ApiError(0, "aborted", {}, "aborted")));
    signal?.addEventListener("abort", () => request.abort(), { once: true });
    if (signal?.aborted) {
      reject(new ApiError(0, "aborted", {}, "aborted"));
      return;
    }
    request.send(form);
  });
}
