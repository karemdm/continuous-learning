/**
 * Tiny helper to build DOM nodes without innerHTML (texts are always set as text, never parsed as HTML).
 * @module shell/dom
 */

/**
 * Build an element.
 * @param {string} tag - the tag name, for example "div".
 * @param {Object} [props] - attributes and handlers. `class` sets the class list, `text` sets the text,
 *   `style` sets the inline style through the CSSOM (the page refuses a style attribute), `on<event>` adds a
 *   listener (`onclick`), `true` writes a bare attribute, `false`, `null` and `undefined`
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
    } else if (name === "style") {
      node.style.cssText = value;  // through the CSSOM: the Content-Security-Policy refuses a style attribute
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

const SVG_NAMESPACE = "http://www.w3.org/2000/svg";

/**
 * Build an SVG element.
 * @param {string} name - the tag, for example "line".
 * @param {Object<string, string|number>} [attributes] - its attributes (written as strings; `style` goes through the CSSOM).
 * @param {string} [text] - its text, for a `text` element.
 * @returns {SVGElement} the element.
 */
export function svg(name, attributes = {}, text = "") {
  const node = document.createElementNS(SVG_NAMESPACE, name);
  for (const [key, value] of Object.entries(attributes)) {
    if (key === "style") {
      node.style.cssText = String(value);  // through the CSSOM: the Content-Security-Policy refuses a style attribute
    } else {
      node.setAttribute(key, String(value));
    }
  }
  node.textContent = text;
  return node;
}

/**
 * Turn a pointer position into relative image coordinates.
 * @param {HTMLElement} surface - the element the image fills.
 * @param {PointerEvent|MouseEvent} event - the event.
 * @returns {{x: number, y: number, rect: DOMRect}} the point (may be outside 0..1) and the frame on screen.
 */
export function toImage(surface, event) {
  const rect = surface.getBoundingClientRect();
  return { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height, rect };
}

/**
 * Tell whether the person asked the system for less motion.
 * @returns {boolean} true when animations and smooth scrolling should be skipped.
 */
export function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Show or hide a block of details and say so on its button.
 * @param {HTMLElement} more - the details.
 * @param {HTMLElement} toggle - the button that opens them.
 */
export function flipDetails(more, toggle) {
  more.hidden = !more.hidden;
  toggle.setAttribute("aria-expanded", String(!more.hidden));
}
