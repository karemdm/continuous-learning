/**
 * The state of the Label screen: one object that every function of the screen receives (`s`).
 * @module components/label/label-state
 */

/**
 * Make the state of the Label screen: what `mountLabel` received; the rest is added by the builders of `label-init.js`.
 * @param {HTMLElement} root - the page.
 * @param {Object} project - the project and its type.
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @param {Object|null} scope - the task or job worked on, or null.
 * @returns {Object} the state, shared by every function of the screen.
 */
export function createState(root, project, signal, scope) {
  return { root, project, signal, scope };
}

/**
 * Find an element of the screen.
 * @param {Object} s - the state of the screen.
 * @param {string} selector - the CSS selector.
 * @returns {HTMLElement|null} the element.
 */
export function q(s, selector) {
  return s.root.querySelector(selector);
}
