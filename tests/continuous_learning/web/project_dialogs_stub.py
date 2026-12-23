"""The stub of the page the project dialogs run in: the API answers, the toasts and the typing helpers."""

# ruff: noqa: E501 (lines of JavaScript)

PROJECT_DIALOGS_STUB = """
const setAttribute = Element.prototype.setAttribute;
Element.prototype.setAttribute = function (name, value) {
  setAttribute.call(this, name, value);
  if (name === "value") this.value = String(value);  // a field built with a value shows it, as in a browser
};
globalThis.HTMLInputElement = Element;
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const requests = [];
const answers = {
  "/api/types": { types: [{ id: "classification" }, { id: "detection" }, { id: "anomaly" }] },
  "/api/templates": { templates: [] },
  "/api/projects": { projects: [] },
  "/api/projects/p1/impact": { images: 12, labels: 3, references: 0, suggestions: 0, busy: null },
};
globalThis.fetch = async (url, init = {}) => {
  const method = init.method ?? "GET";
  requests.push([method, String(url), init.body ? JSON.parse(init.body) : null]);
  const data = method === "GET" ? answers[String(url)] : { id: "p2", name: "New" };
  return { ok: true, status: init.method === "DELETE" ? 204 : 200, json: async () => data, headers: new Headers() };
};
const created = [];
const type = (input, text) => {
  input.value = text;
  input.dispatchEvent(new Event("input"));
};
const enter = (target) => target.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: "Enter" }));
const openNew = async () => {
  await mod.newProjectDialog((project) => created.push(project.id));
  const dialog = document.querySelector("dialog");
  return { dialog, name: dialog.querySelector("#np-name"), create: dialog.querySelector(".dialog-foot .btn-primary"),
    boxes: [...dialog.querySelectorAll('input[name="np-type"]')], general: dialog.querySelectorAll('[role="alert"]').at(-1) };
};
"""
