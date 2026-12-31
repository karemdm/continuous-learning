/**
 * The "Training set" dialog of Data > Export: the labeled images of the type split into train, validation and test,
 * written in the format the type is trained in, with a manifest that says how the set was made.
 *
 * Three sections, top to bottom: the split (the shares, 70, 15 and 15 by default; whether the images kept to measure
 * go in, to test only; and, folded, the seed, the stratification by class and the grouping of near-copies and import
 * batches), the preview (images per part and per class, read again from the server at each change, with a warning
 * for a class that has fewer than 3 images in a part), then the format and the folder. The export runs in the queue:
 * the dialog closes and the export card of the Data page follows it until it says it is done.
 * @module components/training-set-dialog
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { Debounce } from "../shell/debounce.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { CLASSIFICATION } from "../shell/types.js";
import { createFolderField, createFormatChoice, formatBody, rememberFormat, sendToFolder } from "./training-set-form.js";

/** The parts, in the order of the table and of the request. */
const PARTS = ["train", "val", "test"];
const DEFAULT_SHARES = { train: 70, val: 15, test: 15 };
const PART_TEXT = { train: "ui.trainset.part.train", val: "ui.trainset.part.val", test: "ui.trainset.part.test" };
const SEED_MAX = 2 ** 32 - 1;
const PREVIEW_DELAY_MS = 250;
/** The classes with too few images listed before the rest is folded. */
const FEW_SHOWN = 4;

/**
 * Read the shares typed.
 * @param {Object<string, HTMLInputElement>} inputs - the fields of the shares.
 * @returns {{shares: Object<string, number>|null, total: number}} the shares (null when one is not a whole number
 *   from 0 to 100) and their total.
 */
function readShares(inputs) {
  const shares = {};
  let total = 0;
  for (const part of PARTS) {
    const value = Number(inputs[part].value);
    if (inputs[part].value.trim() === "" || !Number.isInteger(value) || value < 0 || value > 100) {
      return { shares: null, total: Number.NaN };
    }
    shares[part] = value;
    total += value;
  }
  return { shares, total };
}

/**
 * Say what is wrong with the shares, before asking the server.
 * @param {{shares: Object<string, number>|null, total: number}} read - what `readShares` gave.
 * @returns {string} the sentence, or "" when they are good.
 */
function sharesProblem(read) {
  if (read.shares === null) {
    return t("ui.trainset.shares.whole");
  }
  if (read.total !== 100) {
    return t("ui.trainset.shares.total", { total: read.total });
  }
  return read.shares.train === 0 ? t("ui.trainset.shares.train") : "";
}

/**
 * Build the body of the preview and of the export.
 * @param {Object} s - the state of the dialog.
 * @returns {Object|null} the body, or null when the shares or the seed are not valid.
 */
function splitBody(s) {
  const read = readShares(s.shares);
  const seedText = s.seed.value.trim();
  const seed = Number(seedText);
  const seedValid = seedText === "" || (Number.isInteger(seed) && seed >= 0 && seed <= SEED_MAX);
  s.sharesError.textContent = sharesProblem(read);
  s.seedError.textContent = seedValid ? "" : t("ui.trainset.seed_invalid");
  if (s.sharesError.textContent || !seedValid) {
    return null;
  }
  const body = { type: s.project.type, ...read.shares, stratify: s.stratify.checked, group: s.group.checked, measure: s.measure.checked };
  if (seedText !== "") {
    body.seed = seed;
  }
  return body;
}

/**
 * Draw the table of the preview: one row per class, one column per part, the images of each part at the bottom.
 * @param {Object} preview - the answer of the preview.
 * @param {string} [type] - the annotation type: in classification an image with no class is "None of these".
 * @returns {HTMLElement} the table.
 */
export function previewTable(preview, type = "") {
  const few = new Set(preview.few.map((item) => `${item.class}/${item.part}`));
  const head = el("tr", {}, el("th", { scope: "col", text: t("ui.trainset.preview.class") }), ...PARTS.map((part) => el("th", { scope: "col", class: "num", text: `${t(PART_TEXT[part])} · ${preview.actual[part]}%` })));
  const rows = preview.classes.map((item) => el("tr", {}, el("th", { scope: "row", text: item.name }), ...PARTS.map((part) => {
    const count = preview.parts[part].classes[item.id] ?? 0;
    const low = few.has(`${item.id}/${part}`);
    return low ? el("td", { class: "num trainset-few" }, el("span", { "aria-hidden": "true" }, icon("warning")), formatNumber(count)) : el("td", { class: "num", text: formatNumber(count) });
  })));
  if (PARTS.some((part) => preview.parts[part].no_object > 0)) {
    rows.push(el("tr", {}, el("th", { scope: "row", text: t(type === CLASSIFICATION ? "ui.label.none_of_these" : "ui.trainset.preview.no_object") }), ...PARTS.map((part) => el("td", { class: "num", text: formatNumber(preview.parts[part].no_object) }))));
  }
  const total = el("tr", { class: "trainset-total" }, el("th", { scope: "row", text: t("ui.trainset.preview.images") }), ...PARTS.map((part) => el("td", { class: "num", text: formatNumber(preview.parts[part].images) })));
  return el("div", { class: "table-frame trainset-table" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.trainset.preview.title") }), el("thead", {}, head), el("tbody", {}, ...rows, total)));
}

/**
 * Write the note that the split is not the one asked for, with both sets of shares; null when it is close.
 * @param {Object} preview - the answer of the preview.
 * @returns {HTMLElement|null} the note, or null when the shares are the ones asked for.
 */
export function differsNote(preview) {
  if (!preview.differs) {
    return null;
  }
  const join = (shares) => PARTS.map((part) => `${shares[part]}%`).join(" / ");
  return el("p", { class: "muted", role: "note", text: t("ui.trainset.preview.differs", { asked: join(preview.shares), actual: join(preview.actual) }) });
}

/**
 * Write the warning about the classes with too few images in a part, one line per class; past `FEW_SHOWN` classes
 * the rest is folded, and the whole warning is closed until the person opens it.
 * @param {Object} preview - the answer of the preview.
 * @returns {HTMLElement|null} the warning, or null when every class has enough.
 */
export function fewWarning(preview) {
  if (preview.few.length === 0 && preview.empty.length === 0) {
    return null;
  }
  const byClass = new Map();
  for (const item of preview.few) {
    byClass.set(item.class, [...(byClass.get(item.class) ?? []), t("ui.trainset.few.part", { part: t(PART_TEXT[item.part]), count: item.images })]);
  }
  const names = new Map(preview.classes.map((item) => [item.id, item.name]));
  const items = [...byClass].map(([id, parts]) => el("li", { text: t("ui.trainset.few.item", { name: names.get(id) ?? id, parts: parts.join(", ") }) }));
  const rest = items.splice(FEW_SHOWN);
  const more = rest.length > 0 ? el("details", { class: "export-written" }, el("summary", { text: t("ui.trainset.few.more", { count: rest.length }) }), el("ul", {}, ...rest)) : null;
  const empty = preview.empty.length > 0 ? el("p", { text: t("ui.trainset.few.empty", { classes: [...new Set(preview.empty.map((item) => names.get(item.class) ?? item.class))].join(", ") }) }) : null;
  return el("details", { class: "trainset-warning", role: "note" }, el("summary", { text: t("ui.trainset.few.title", { minimum: preview.minimum }) }), el("ul", {}, ...items), more, empty);
}

/**
 * Draw the answer of the preview.
 * @param {Object} s - the state of the dialog.
 * @param {Object} preview - the answer.
 */
function showPreview(s, preview) {
  if (s.seed.value.trim() === "") {
    s.seed.value = String(preview.seed);
  }
  const images = PARTS.reduce((sum, part) => sum + preview.parts[part].images, 0);
  if (images === 0) {
    s.preview.replaceChildren(el("p", { class: "muted", text: t("ui.trainset.preview.empty") }));
    return;
  }
  s.preview.replaceChildren(el("p", { class: "muted", text: t("ui.trainset.preview.total", { count: images, shown: formatNumber(images) }) }), previewTable(preview, s.project.type), differsNote(preview), fewWarning(preview));
}

/**
 * Ask the server how the images would split, and draw it; an older answer never covers a newer one.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<void>} resolves when the preview is drawn.
 */
async function refresh(s) {
  const body = splitBody(s);
  if (body === null) {
    s.preview.replaceChildren(el("p", { class: "muted", text: t("ui.trainset.preview.waiting") }));
    return;
  }
  const asked = ++s.asked;
  s.preview.setAttribute("aria-busy", "true");
  try {
    const preview = await api(`/api/projects/${s.project.id}/export/split-preview`, { method: "POST", body, quiet: true });
    if (asked === s.asked) {
      showPreview(s, preview);
    }
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    if (asked === s.asked) {
      s.preview.replaceChildren(el("p", { class: "field-error", text: errorText(failure) }));
    }
  } finally {
    if (asked === s.asked) {
      s.preview.removeAttribute("aria-busy");
    }
  }
}

/**
 * Make a checkbox with its text.
 * @param {string} id - the id of the input.
 * @param {boolean} checked - whether it starts checked.
 * @param {string} text - the text.
 * @param {string} [hint] - a quiet line under the text.
 * @returns {{label: HTMLElement, input: HTMLInputElement}} the label and its input.
 */
function checkbox(id, checked, text, hint) {
  const input = el("input", { type: "checkbox", id });
  input.checked = checked;
  return { input, label: el("label", { class: "check", for: id }, input, el("span", {}, text, hint ? el("span", { class: "muted export-hint", text: hint }) : null)) };
}

/**
 * Build the section of the split: the shares, the images kept to measure, and folded, the seed and the two rules.
 * @param {Object} s - the state of the dialog (it gets the fields).
 * @returns {HTMLElement} the section.
 */
function splitSection(s) {
  s.shares = {};
  const fields = PARTS.map((part) => {
    const id = `trainset-share-${part}`;
    s.shares[part] = el("input", { class: "input", id, type: "number", inputmode: "numeric", min: "0", max: "100", step: "1", value: String(DEFAULT_SHARES[part]), "aria-describedby": "trainset-shares-error" });
    return el("div", { class: "field trainset-share" }, el("label", { class: "field-label", for: id, text: `${t(PART_TEXT[part])} (%)` }), s.shares[part]);
  });
  s.sharesError = el("p", { class: "field-error", id: "trainset-shares-error", role: "alert" });
  const measure = checkbox("trainset-measure", false, t("ui.trainset.measure"), t("ui.trainset.measure_hint"));
  const stratify = checkbox("trainset-stratify", true, t("ui.trainset.stratify"), t("ui.trainset.stratify_hint"));
  const group = checkbox("trainset-group", true, t("ui.trainset.group"), t("ui.trainset.group_hint"));
  Object.assign(s, { measure: measure.input, stratify: stratify.input, group: group.input });
  s.seed = el("input", { class: "input trainset-seed", id: "trainset-seed", type: "number", inputmode: "numeric", min: "0", max: String(SEED_MAX), step: "1", "aria-describedby": "trainset-seed-help trainset-seed-error" });
  s.seedError = el("p", { class: "field-error", id: "trainset-seed-error", role: "alert" });
  const seed = el("div", { class: "field" }, el("label", { class: "field-label", for: "trainset-seed", text: t("ui.trainset.seed") }), s.seed, s.seedError, el("p", { class: "muted", id: "trainset-seed-help", text: t("ui.trainset.seed_help") }));
  const more = el("details", { class: "export-written" }, el("summary", { text: t("ui.trainset.more") }), el("div", { class: "form" }, seed, stratify.label, group.label));
  return el("fieldset", { class: "trainset-section" }, el("legend", { class: "field-label", text: t("ui.trainset.split") }), el("div", { class: "trainset-shares" }, ...fields), s.sharesError, measure.label, more);
}

/**
 * Ask the server to export; the dialog closes once the job is queued.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open.
 */
async function start(s) {
  const body = splitBody(s);
  if (body === null) {
    (s.sharesError.textContent ? s.shares.train : s.seed).focus();
    return false;
  }
  const job = await sendToFolder(s.folder, `/api/projects/${s.project.id}/export/training-set`, { ...body, ...formatBody(s.project.type, s.format.chosen) });
  if (job === null) {
    return false;
  }
  rememberFormat(s.format.chosen);
  window.setTimeout(() => s.onStarted(job), 0);
  return undefined;
}

/**
 * Open the dialog.
 * @param {Object} options - what to show.
 * @param {{id: string, name: string, type: string}} options.project - the project and the annotation type worked on.
 * @param {Function} options.onStarted - called with the queued job after the dialog closed.
 */
export function openTrainingSetDialog({ project, onStarted }) {
  const s = { project, onStarted, asked: 0 };
  // the preview is read again a moment after the last change
  s.schedule = new Debounce(() => refresh(s), PREVIEW_DELAY_MS);
  const split = splitSection(s);
  s.preview = el("div", { class: "trainset-preview", role: "status", "aria-live": "polite" }, el("p", { class: "muted", text: t("ui.trainset.preview.reading") }));
  s.format = createFormatChoice(project.type, project.multi_label === true);
  s.folder = createFolderField("trainset-folder", s.project.id);
  const previewSection = el("section", { class: "trainset-section", "aria-labelledby": "trainset-preview-title" }, el("h3", { class: "field-label", id: "trainset-preview-title", text: t("ui.trainset.preview.title") }), s.preview);
  const body = el("div", { class: "form trainset" }, el("p", { text: t("ui.trainset.intro", { name: project.name }) }), split, previewSection, s.format.element, s.folder.element, el("details", { class: "export-written" }, el("summary", { text: t("ui.export.written") }), el("p", { class: "muted", text: t("ui.trainset.written") })), s.folder.general);
  split.addEventListener("input", () => s.schedule.run());
  split.addEventListener("change", () => s.schedule.run());
  openDialog({ title: t("ui.trainset.title"), body, initialFocus: "#trainset-share-train", onClose: () => s.schedule.cancel(), actions: [{ label: t("ui.export.start"), kind: "primary", onClick: () => start(s) }] });
  refresh(s);
}
