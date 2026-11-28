/**
 * Tiny helper to build DOM nodes without innerHTML (texts are always set as text, never parsed as HTML).
 * @module shell/dom
 */

/**
 * Build an element.
 * @param {string} tag - the tag name, for example "div".
 * @param {Object} [props] - attributes and handlers. `class` sets the class list, `text` sets the text,
 *   `on<event>` adds a listener (`onclick`), `true` writes a bare attribute, `false`, `null` and `undefined`
 *   skip it, and any other value is written as an attribute.
 * @param {...(Node|string|null|undefined|false)} children - nodes or text to append (empty values are skipped).
 * @returns {HTMLElement} the element.
 */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value === false || value === null || value === undefined) {
      continue;
    }
    if (name === "class") {
      node.className = value;
    } else if (name === "text") {
      node.textContent = value;
    } else if (name.startsWith("on")) {
      node.addEventListener(name.slice(2), value);
    } else {
      node.setAttribute(name, value === true ? "" : String(value));
    }
  }
  for (const child of children) {
    if (child !== null && child !== undefined && child !== false) {
      node.append(child);
    }
  }
  return node;
}

/**
 * Remove every child of a node.
 * @param {Node} node - the node to empty.
 */
export function clear(node) {
  node.replaceChildren();
}
