"""A small DOM in plain JavaScript, so a module of the interface that builds nodes runs in Node.

``dom_run`` runs a script as ``node_run`` does, with ``document``, ``localStorage``, ``matchMedia``,
``requestAnimationFrame`` and ``fakeClock()`` (timers that run only when the test advances them) defined
first. The elements keep their tag, classes, attributes, data, style, children, text and listeners;
``querySelector`` understands tags, ``.class``, ``#id`` and ``[attr]`` or ``[attr="value"]`` (also with
``^=``, ``$=``, ``*=``, ``~=``, ``|=``) joined in one compound, and several compounds split by spaces or
commas.
"""

import json
import re
from html.parser import HTMLParser
from types import SimpleNamespace

from tests.continuous_learning.web.page_helpers import node_run

from continuous_learning import __version__
from continuous_learning.core.errors import texts
from continuous_learning.web.pages import PROJECT_SECTIONS, STATIC_DIR, TEMPLATES, VERSIONED_PREFIX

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
      const handler = at[`on${event.type}`];  // a handler set as a property (button.onclick = ...)
      if (typeof handler === "function") handler.call(at, event);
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
  cloneNode(deep = false) {
    const copy = this.copy();
    if (deep) copy.append(...this.childNodes.map((c) => c.cloneNode(true)));
    return copy;
  }
  copy() { return new this.constructor(); }
}
class StubText extends StubNode {
  constructor(text) { super(); this.data = text; }
  get textContent() { return this.data; }
  set textContent(value) { this.data = String(value); }
  get nodeValue() { return this.data; }
  copy() { return new StubText(this.data); }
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
      deleteProperty: (_, key) => { node.attributes.delete(`data-${kebab(String(key))}`); return true; },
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
  // what was typed or set; else an option's value or text, the chosen option of a select, the attribute
  get value() {
    if (this.typed !== undefined) return this.typed;
    if (this.localName === "option") return this.getAttribute("value") ?? this.textContent;
    if (this.localName === "select") {
      return (this.options.find((o) => o.selected) ?? this.options[0])?.value ?? "";
    }
    return this.getAttribute("value") ?? "";
  }
  set value(text) {  // a number in a progress bar, text elsewhere
    this.typed = ["progress", "meter"].includes(this.localName) ? Number(text) : String(text ?? "");
  }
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
        const [, name, op = "", value] = part.match(/^\[([\w-]+)(?:([~|^$*]?)=["']?([^"'\]]*)["']?)?\]$/);
        const have = this.getAttribute(name);
        if (value === undefined || have === null) return value === undefined && have !== null;
        const test = {
          "^": () => have.startsWith(value),
          $: () => have.endsWith(value),
          "*": () => have.includes(value),
          "~": () => have.split(/\s+/).includes(value),
          "|": () => have === value || have.startsWith(`${value}-`),
        };
        return (test[op] ?? (() => have === value))();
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
  setSelectionRange() {}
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
  copy() {
    const node = new StubElement(this.localName);
    this.attributes.forEach((value, name) => node.attributes.set(name, value));
    if (this.content) node.content = this.content.cloneNode(true);
    return node;
  }
  get options() { return this.querySelectorAll("option"); }
  get selectedIndex() { return this.options.findIndex((o) => o.value === this.value); }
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
globalThis.getComputedStyle = (node) => new Proxy(node.style, {  // the inline style; "" for what is not set
  get: (style, key) => {
    if (!(key in style)) return "";
    return typeof style[key] === "function" ? style[key].bind(style) : style[key];
  },
});
globalThis.MutationObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
globalThis.Image = class extends StubElement {  // an original is never decoded, as it is never loaded
  constructor() { super("img"); }
  decode() { return new Promise(() => {}); }
};
const windowEvents = new StubNode();  // the listeners of window (resize, hashchange, keydown, ...)
for (const name of ["addEventListener", "removeEventListener", "dispatchEvent"]) {
  globalThis[name] = windowEvents[name].bind(windowEvents);
}
globalThis.location = {  // setting the hash fires "hashchange" afterwards, as a browser does
  at: "",
  replaced: [],
  get hash() { return this.at; },
  set hash(value) {
    const next = value === "" || String(value).startsWith("#") ? String(value) : `#${value}`;
    const changed = next !== this.at;
    this.at = next;
    if (changed) realSetTimeout(() => dispatchEvent(new Event("hashchange")), 0);
  },
  get href() { return `http://localhost/${this.at}`; },
  pathname: "/",
  search: "",
  origin: "http://localhost",
  replace(url) { this.replaced.push(String(url)); },
  assign(url) { this.replaced.push(String(url)); },
  reload() {},
};
globalThis.history = {  // a new address of the same page only changes the hash, without "hashchange"
  state: null,
  pushState(state, _, url) { if (url) location.at = String(url).slice(String(url).indexOf("#")); },
  replaceState(state, _, url) { if (url) location.at = String(url).slice(String(url).indexOf("#")); },
  back() {},
};
globalThis.pressKey = (code, extra = {}) => {  // a key pressed where the focus is (or on extra.target)
  const event = new Event("keydown", { bubbles: true, cancelable: true });
  const { target = document.activeElement ?? document.body, ...keys } = extra;
  const none = { key: "", shiftKey: false, ctrlKey: false, metaKey: false, altKey: false };
  Object.assign(event, { code, ...none, ...keys });
  target.dispatchEvent(event);
  return event.defaultPrevented;
};
globalThis.calls = [];
globalThis.mockApi = (routes) => {  // fetch answered from routes by URL; every call is kept in `calls`
  // a route is the JSON, {status, json}, or a function of {method, url, body} that gives one of them
  globalThis.fetch = async (url, init = {}) => {
    const method = init.method ?? "GET";
    const body = init.body === undefined ? undefined : JSON.parse(init.body);
    calls.push({ method, url: String(url), body });
    const path = String(url).split("?")[0];
    const tried = [`${method} ${url}`, `${method} ${path}`, String(url), path];
    const starts = (k) => k.endsWith("*") && tried.some((one) => one.startsWith(k.slice(0, -1)));
    // the route of the address, else the longest "<start>*" key that the address starts with
    const key = tried.find((k) => k in routes)
      ?? Object.keys(routes).filter(starts)
        .sort((a, b) => b.length - a.length)[0];
    const route = key === undefined ? { status: 404, json: { code: "not_found" } } : routes[key];
    const answer = typeof route === "function" ? await route({ method, url: String(url), body }) : route;
    const full = answer !== null && typeof answer === "object" && "status" in answer && "json" in answer;
    const status = full ? answer.status : 200;
    return {
      status, ok: status < 400, headers: { get: () => null }, json: async () => (full ? answer.json : answer),
    };
  };
};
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
  progress: { done: 0, total: 0, unit: "items", phase: null, kept: 0 }, eta_seconds: null,
  created: "2026-01-01T00:00:00+00:00", started: null, finished: null, params: {}, result: null,
  error_code: null, error_params: {}, device: null, resumed: 0, earlier_seconds: 0, cancel_requested: false,
  resumable: false, pausable: false, ahead: 0,
  ...over,
});
"""


def js_url(*parts: str) -> str:
    """The address of a module under ``static/js`` as a JavaScript string, for an ``import()`` in a script.

    Args:
        parts: the path of the module, for example ``("shell", "hotkeys.js")``.

    Returns:
        The quoted ``file:`` address.
    """
    return json.dumps(STATIC_DIR.joinpath("js", *parts).as_uri())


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
    """The elements of a piece of HTML as ``[tag, attributes, children]`` (text is left out).

    The elements of a ``<template>`` are its children, as in the source; ``page_script`` puts them in its
    ``content``.
    """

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


PAGE_BUILDER = (
    "const build = ([tag, attributes, kids]) => {\n"
    "  const node = document.createElement(tag);\n"
    "  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));\n"
    "  const into = tag === 'template' ? (node.content = document.createDocumentFragment()) : node;\n"
    "  kids.forEach((kid) => into.append(build(kid)));\n"
    "  return node;\n"
    "};\n"
)

# a 2D context that draws nothing: a canvas of a whole screen can be painted (its pixels stay empty)
CANVAS_2D = """
const NO_OP = () => {};
Element.prototype.getContext = function getContext() {
  const canvas = this;
  return new Proxy({ canvas }, {
    get: (context, key) => {
      if (key in context) return context[key];
      if (key === "getImageData" || key === "createImageData") {
        return (...size) => {
          const [width, height] = size.length >= 4 ? size.slice(2) : size;
          return { width, height, data: new Uint8ClampedArray(Math.max(0, width * height * 4)) };
        };
      }
      if (key === "measureText") return (text) => ({ width: String(text).length * 6 });
      return NO_OP;
    },
    set: (context, key, value) => { context[key] = value; return true; },
  });
};
"""


def page_script() -> str:
    """JavaScript that defines ``buildPage()`` and ``openView(id)``: the browser page in the small DOM.

    ``buildPage()`` fills ``<body>`` with the elements of the page the server writes (the shell, ``#view``,
    the ``<template>`` of every screen with its ``content``, ``#toasts``); ``openView(id)`` puts a copy of a
    template in
    ``#view`` as the router does and gives it. Texts are left out: the scripts write them as keys.

    Returns:
        The script to put before the body of ``dom_run``.
    """
    request = SimpleNamespace(base_url="http://localhost/")
    html = TEMPLATES.get_template("index.html").render(
        request=request,
        lang="en",
        t=texts("en"),
        sections=PROJECT_SECTIONS,
        version=__version__,
        build="test",
        versioned=VERSIONED_PREFIX,
        page_modules={},
    )
    body = html[html.index("<body") : html.rindex("</body>")]
    parser = TemplateTree()
    parser.feed(body)
    page = parser.root[2][0]
    return (
        f"const PAGE = {json.dumps(page)};\n" + PAGE_BUILDER + "const buildPage = () => {\n"
        "  Object.entries(PAGE[1]).forEach(([name, value]) => document.body.setAttribute(name, value));\n"
        "  document.body.replaceChildren(...PAGE[2].map(build));\n"
        "};\n" + CANVAS_2D + "const openView = (id) => {\n"
        "  const page = document.createElement('div');\n"
        "  page.className = 'view-page';\n"
        "  page.append(document.getElementById(id).content.cloneNode(true));\n"
        "  document.getElementById('view').replaceChildren(page);\n"
        "  return page;\n"
        "};\n"
    )
