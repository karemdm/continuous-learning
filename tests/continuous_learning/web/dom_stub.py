"""A small DOM in plain JavaScript, so a module of the interface that builds nodes runs in Node.

``dom_run`` runs a script as ``node_run`` does, with ``document``, ``localStorage``, ``matchMedia``,
``requestAnimationFrame`` and ``fakeClock()`` (timers that run only when the test advances them) defined
first. The elements keep their tag, classes, attributes, data, style, children, text and listeners;
``querySelector`` understands tags, ``.class``, ``#id`` and ``[attr]`` or ``[attr="value"]`` joined in one
compound, and several compounds split by spaces or commas.
"""

import json
import re
from html.parser import HTMLParser

from tests.continuous_learning.web.page_helpers import node_run

from continuous_learning.web.pages import STATIC_DIR

DOM_STUB = r"""
const camel = (name) => name.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
const kebab = (name) => name.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`);
class StubNode {
  constructor() { this.parentNode = null; this.childNodes = []; this.listeners = {}; }
  get parentElement() { return this.parentNode; }
  get firstChild() { return this.childNodes[0] ?? null; }
  get lastChild() { return this.childNodes.at(-1) ?? null; }
  get children() { return this.childNodes.filter((c) => c instanceof StubElement); }
  get firstElementChild() { return this.children[0] ?? null; }
  get lastElementChild() { return this.children.at(-1) ?? null; }
  get isConnected() { return this.parentNode ? this.parentNode.isConnected : this === document; }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(""); }
  set textContent(value) { this.replaceChildren(String(value ?? "")); }
  wrap(child) { return child instanceof StubNode ? child : new StubText(String(child)); }
  insert(child, index) {
    const node = this.wrap(child);
    if (node instanceof StubFragment) {
      node.childNodes.slice().forEach((c, i) => this.insert(c, index + i));
      return node;
    }
    node.remove();
    node.parentNode = this;
    this.childNodes.splice(index, 0, node);
    return node;
  }
  append(...items) { items.forEach((c) => this.insert(c, this.childNodes.length)); }
  appendChild(child) { return this.insert(child, this.childNodes.length); }
  prepend(...items) { items.reverse().forEach((c) => this.insert(c, 0)); }
  insertBefore(child, ref) {
    return this.insert(child, ref ? this.childNodes.indexOf(ref) : this.childNodes.length);
  }
  replaceChildren(...items) {
    this.childNodes.slice().forEach((c) => c.remove());
    this.append(...items);
  }
  removeChild(child) { child.remove(); return child; }
  remove() {
    if (this.parentNode) {
      const siblings = this.parentNode.childNodes;
      siblings.splice(siblings.indexOf(this), 1);
      this.parentNode = null;
    }
  }
  before(...items) {
    const p = this.parentNode;
    items.forEach((c) => p.insert(c, p.childNodes.indexOf(this)));
  }
  after(...items) {
    const p = this.parentNode;
    items.reverse().forEach((c) => p.insert(c, p.childNodes.indexOf(this) + 1));
  }
  replaceWith(...items) { this.before(...items); this.remove(); }
  contains(node) {
    for (let at = node; at; at = at.parentNode) { if (at === this) return true; }
    return false;
  }
  addEventListener(type, fn, options) {
    (this.listeners[type] ??= []).push(fn);
    options?.signal?.addEventListener("abort", () => this.removeEventListener(type, fn));
  }
  removeEventListener(type, fn) {
    this.listeners[type] = (this.listeners[type] ?? []).filter((f) => f !== fn);
  }
  dispatchEvent(event) {
    if (!event.target) Object.defineProperty(event, "target", { value: this, configurable: true });
    for (let at = this; at; at = event.bubbles ? at.parentNode : null) {
      Object.defineProperty(event, "currentTarget", { value: at, configurable: true });
      (at.listeners[event.type] ?? []).slice().forEach((fn) => fn.call(at, event));
      if (event.cancelBubble) break;
    }
    return !event.defaultPrevented;
  }
  descendants() { return this.children.flatMap((c) => [c, ...c.descendants()]); }
  querySelectorAll(selector) {
    return this.descendants().filter((node) => node.matches(selector));
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  getElementById(id) { return this.querySelector(`#${id}`); }
}
class StubText extends StubNode {
  constructor(text) { super(); this.data = text; }
  get textContent() { return this.data; }
  set textContent(value) { this.data = String(value); }
  get nodeValue() { return this.data; }
}
class StubFragment extends StubNode {}
const PROPS = ["id", "type", "name", "href", "src", "title", "role", "placeholder", "for", "alt",
  "min", "max", "step", "tabindex"];
class StubElement extends StubNode {
  constructor(tag) {
    super();
    this.tagName = tag.toUpperCase();
    this.attributes = new Map();
    this.style = new StubStyle();
    this.value = "";
    this.checked = false;
    this.scrollTop = 0;
    this.scrollLeft = 0;
    const node = this;
    this.dataset = new Proxy({}, {
      get: (_, key) => node.attributes.get(`data-${kebab(String(key))}`),
      set: (_, key, value) => {
        node.attributes.set(`data-${kebab(String(key))}`, String(value));
        return true;
      },
      deleteProperty: (_, key) => node.attributes.delete(`data-${kebab(String(key))}`),
      has: (_, key) => node.attributes.has(`data-${kebab(String(key))}`),
      ownKeys: () => [...node.attributes.keys()]
        .filter((k) => k.startsWith("data-"))
        .map((k) => camel(k.slice(5))),
      getOwnPropertyDescriptor: (_, key) => (node.attributes.has(`data-${kebab(String(key))}`)
        ? { enumerable: true, configurable: true, value: node.attributes.get(`data-${kebab(String(key))}`) }
        : undefined),
    });
    this.classList = {
      list: () => (node.attributes.get("class") ?? "").split(/\s+/).filter(Boolean),
      write: (names) => node.attributes.set("class", [...new Set(names)].join(" ")),
      contains: (name) => node.classList.list().includes(name),
      add: (...names) => node.classList.write([...node.classList.list(), ...names]),
      remove: (...names) => node.classList.write(node.classList.list().filter((n) => !names.includes(n))),
      toggle: (name, force) => {
        const on = force ?? !node.classList.contains(name);
        (on ? node.classList.add : node.classList.remove)(name);
        return on;
      },
      replace: (a, b) => node.classList.write(node.classList.list().map((n) => (n === a ? b : n))),
      get length() { return node.classList.list().length; },
      [Symbol.iterator]: () => node.classList.list()[Symbol.iterator](),
    };
  }
  get localName() { return this.tagName.toLowerCase(); }
  get className() { return this.attributes.get("class") ?? ""; }
  set className(value) { this.attributes.set("class", String(value)); }
  get hidden() { return this.attributes.has("hidden"); }
  set hidden(on) { this.toggleAttribute("hidden", Boolean(on)); }
  get disabled() { return this.attributes.has("disabled"); }
  set disabled(on) { this.toggleAttribute("disabled", Boolean(on)); }
  get innerText() { return this.textContent; }
  set innerText(value) { this.textContent = value; }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.has(name) ? this.attributes.get(name) : null; }
  hasAttribute(name) { return this.attributes.has(name); }
  removeAttribute(name) { this.attributes.delete(name); }
  toggleAttribute(name, force) {
    const on = force ?? !this.attributes.has(name);
    if (on) this.attributes.set(name, ""); else this.attributes.delete(name);
    return on;
  }
  matchesOne(compound) {
    const parts = compound.match(/^[a-zA-Z][\w-]*|\.[\w-]+|#[\w-]+|\[[^\]]+\]|:[\w-]+(\([^)]*\))?/g) ?? [];
    return parts.every((part) => {
      if (part.startsWith(".")) return this.classList.contains(part.slice(1));
      if (part.startsWith("#")) return this.getAttribute("id") === part.slice(1);
      if (part.startsWith(":")) return part === ":checked" ? this.checked : true;
      if (part.startsWith("[")) {
        const [, name, value] = part.match(/^\[([\w-]+)(?:[~|^$*]?="?([^"\]]*)"?)?\]$/);
        return value === undefined ? this.hasAttribute(name) : this.getAttribute(name) === value;
      }
      return this.localName === part.toLowerCase();
    });
  }
  matches(selector) {
    return selector.split(",").some((alternative) => {
      const chain = alternative.trim().split(/\s*>\s*|\s+/).filter(Boolean);
      if (!this.matchesOne(chain.at(-1))) return false;
      let at = this.parentNode;
      for (const compound of chain.slice(0, -1).reverse()) {
        while (at instanceof StubElement && !at.matchesOne(compound)) at = at.parentNode;
        if (!(at instanceof StubElement)) return false;
        at = at.parentNode;
      }
      return true;
    });
  }
  closest(selector) {
    for (let at = this; at instanceof StubElement; at = at.parentNode) {
      if (at.matches(selector)) return at;
    }
    return null;
  }
  click() { this.dispatchEvent(new Event("click", { bubbles: true, cancelable: true })); }
  focus() { globalThis.document.activeElement = this; }
  blur() { if (globalThis.document.activeElement === this) globalThis.document.activeElement = null; }
  select() {}
  scrollIntoView() {}
  setPointerCapture() {}
  releasePointerCapture() {}
  hasPointerCapture() { return false; }
  showModal() { this.open = true; }
  close() { this.open = false; this.dispatchEvent(new Event("close")); }
  animate() { return { finished: Promise.resolve(), cancel() {} }; }
  getBoundingClientRect() {
    return this.rect ?? { left: 0, top: 0, right: 100, bottom: 100, width: 100, height: 100, x: 0, y: 0 };
  }
  get clientWidth() { return this.getBoundingClientRect().width; }
  get clientHeight() { return this.getBoundingClientRect().height; }
  get offsetWidth() { return this.getBoundingClientRect().width; }
  get offsetHeight() { return this.getBoundingClientRect().height; }
  getContext() { return null; }
}
for (const prop of PROPS) {
  Object.defineProperty(StubElement.prototype, camel(prop === "for" ? "html-for" : prop), {
    get() { return this.getAttribute(prop) ?? ""; },
    set(value) { this.setAttribute(prop, value); },
  });
}
class StubStyle {
  setProperty(name, value) { this[camel(name)] = String(value); this[name] = String(value); }
  getPropertyValue(name) { return this[name] ?? this[camel(name)] ?? ""; }
  removeProperty(name) { delete this[name]; delete this[camel(name)]; }
  get cssText() { return this.text ?? ""; }
  set cssText(value) { this.text = value; }
}
class StubDocument extends StubNode {
  constructor() {
    super();
    this.documentElement = new StubElement("html");
    this.documentElement.parentNode = this;
    this.childNodes = [this.documentElement];
    this.body = new StubElement("body");
    this.documentElement.append(this.body);
    this.activeElement = this.body;
    this.visibilityState = "visible";
  }
  createElement(tag) { return new StubElement(tag); }
  createElementNS(_, tag) { return new StubElement(tag); }
  createTextNode(text) { return new StubText(String(text)); }
  createDocumentFragment() { return new StubFragment(); }
}
const stored = new Map();
globalThis.window = globalThis;
globalThis.Node = StubNode;
globalThis.Element = StubElement;
globalThis.HTMLElement = StubElement;
globalThis.document = new StubDocument();
Object.defineProperty(globalThis, "localStorage", { configurable: true, value: {
  getItem: (k) => (stored.has(k) ? stored.get(k) : null),
  setItem: (k, v) => stored.set(k, String(v)),
  removeItem: (k) => stored.delete(k),
  clear: () => stored.clear(),
} });
globalThis.matchMedia = (query) => ({
  matches: false, media: query, addEventListener() {}, removeEventListener() {},
});
const realSetTimeout = setTimeout;
const realClearTimeout = clearTimeout;
globalThis.requestAnimationFrame = (fn) => realSetTimeout(() => fn(Date.now()), 0);
globalThis.cancelAnimationFrame = (id) => realClearTimeout(id);
globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
globalThis.IntersectionObserver = class { observe() {} unobserve() {} disconnect() {} };
globalThis.innerWidth = 1280;
globalThis.innerHeight = 800;
globalThis.tick = () => new Promise((done) => realSetTimeout(done, 0));
globalThis.fakeClock = () => {  // timers that run only when the test moves the clock: no real waiting
  const timers = new Map();
  let now = 0;
  let last = 0;
  globalThis.setTimeout = (fn, ms = 0, ...args) => {
    last += 1;
    timers.set(last, { at: now + ms, fn, args });
    return last;
  };
  globalThis.clearTimeout = (id) => timers.delete(id);
  const nextDue = (end) => [...timers].filter(([, timer]) => timer.at <= end)
    .sort(([a, x], [b, y]) => x.at - y.at || a - b)[0];
  return {
    pending: () => timers.size,
    advance: async (ms) => {
      const end = now + ms;
      for (let due = nextDue(end); due; due = nextDue(end)) {
        now = due[1].at;
        timers.delete(due[0]);
        due[1].fn(...due[1].args);
        await tick();
      }
      now = end;
    },
  };
};
globalThis.liveSignal = () => new AbortController().signal;  // a real signal that is not aborted
globalThis.jobOut = (over = {}) => ({  // a job as GET /api/jobs/{id} answers: every field of JobOut
  id: "j0001", kind: "sam_encode", lane: "light", project: "p0001", state: "queued",
  progress: { done: 0, total: 0, unit: "items", phase: null }, eta_seconds: null,
  created: "2026-01-01T00:00:00+00:00", started: null, finished: null, params: {}, result: null,
  error_code: null, error_params: {}, device: null, resumed: 0, earlier_seconds: 0, cancel_requested: false,
  ahead: 0,
  ...over,
});
"""


def dom_run(module: tuple[str, ...], script: str, late: bool = False) -> object:
    """Run a script that imports a module of the interface in Node, with the small DOM defined first.

    Args:
        module: the module under ``static/js`` to import as ``mod``.
        script: the body of an async function whose returned value is printed as JSON.
        late: leave the import to the script (``const mod = await load();``), after it has built the page the
            module reads when it loads.

    Returns:
        The value the script returned.
    """
    return node_run(module, DOM_STUB + script, late)


VOID = {"input", "br", "img", "hr", "meta", "link", "source"}


class TemplateTree(HTMLParser):
    """The elements of a piece of HTML as ``[tag, attributes, children]`` (text is left out)."""

    def __init__(self):
        super().__init__()
        self.root: list = ["div", {}, []]
        self.open = [self.root]

    def handle_starttag(self, tag, attrs):
        node = [tag, {name: value or "" for name, value in attrs}, []]
        self.open[-1][2].append(node)
        if tag not in VOID:
            self.open.append(node)

    def handle_startendtag(self, tag, attrs):
        self.open[-1][2].append([tag, {name: value or "" for name, value in attrs}, []])

    def handle_endtag(self, tag):
        if tag not in VOID and len(self.open) > 1:
            self.open.pop()


def template_script(template_id: str) -> str:
    """JavaScript that defines ``fromTemplate()``: a fresh element holding the nodes of a page template.

    The markup is the one of ``<template id=...>`` in ``index.html``, so a page that is tested finds the same
    ids, attributes and nesting as in the browser (texts are not filled in).

    Args:
        template_id: the ``id`` of the template.

    Returns:
        The script to put before the body of ``dom_run``.
    """
    html = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    found = re.search(rf'<template id="{re.escape(template_id)}">(.*?)</template>', html, re.S)
    assert found is not None, template_id
    parser = TemplateTree()
    parser.feed(found.group(1))
    return (
        f"const TREE = {json.dumps(parser.root)};\n"
        "const build = ([tag, attributes, kids]) => {\n"
        "  const node = document.createElement(tag);\n"
        "  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));\n"
        "  kids.forEach((kid) => node.append(build(kid)));\n"
        "  return node;\n"
        "};\n"
        "const fromTemplate = () => build(TREE);\n"
    )
