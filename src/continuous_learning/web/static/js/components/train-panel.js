/**
 * Models > Train: the picker on the left and, on the right, what this run will use (the examples per class, what it is
 * measured on) with the button that starts it; below, the run that is going on with its live charts.
 *
 * A family that learns from the examples (memory) starts the same "learn and suggest" job as Label and Data, with the
 * choices made here. A fine-tuning family starts `POST .../train`; the first time the weights are not downloaded
 * the server asks for consent, and the dialog says the size, the licence and where they are kept. Nothing is promoted
 * here: a version only becomes the one that keeps the suggestions when a person makes it current in Versions; until
 * then the newest version writes them, as in the memory families.
 * @module components/train-panel
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { BOXES_UNIT, OBJECTS_UNIT, deviceKind, deviceOptions, runsAsTraining, variantLabel, writeChoice } from "../shell/families.js";
import { formatDuration, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { requestFilter } from "../shell/image-filter.js";
import { pollJob } from "../shell/poll.js";
import { estimateSeconds, pastRate } from "../shell/train-estimate.js";
import { modelsHref, parseHash, readQuery } from "../shell/routes.js";
import { showToast } from "../shell/toast.js";
import { SHAPE_TYPES, typePath } from "../shell/types.js";
import { createAutoLearnRow } from "./auto-learn-row.js";
import { classSwatch } from "./class-chip.js";
import { askConsent, createLearnPanel } from "./learn-panel.js";
import { createModelPicker, radioMove } from "./model-picker.js";
import { createPopover } from "./popover.js";
import { reserveHref, reserveLink } from "./reserve-link.js";
import { drawRunDetail } from "./run-detail.js";

const MEMORY_FIELDS = ["head", "no_orientation", "symmetries"];
const MAX_CHIPS = 12;  // more classes than this: the first 12 and "+N" with the rest in a popover

/** The texts of the side column for each unit of the examples: a title, the empty sentence, the count and the button. */
const EXAMPLE_WORDS = { title: "ui.models.train.examples", none: "ui.models.train.no_examples", count: "ui.models.train.example_count", start: "ui.models.train.start" };
const BOX_WORDS = { title: "ui.models.train.boxes", none: "ui.models.train.no_boxes", count: "ui.models.train.box_count", start: "ui.models.train.start_boxes" };
const OBJECT_WORDS = { title: "ui.models.train.objects", none: "ui.models.train.no_objects", count: "ui.models.train.object_count", start: "ui.models.train.start_objects" };

/**
 * Make one chip of a class: the swatch, the name and the count (muted).
 * @param {{id: string, name: string, color: string}} item - the class.
 * @param {number} count - its examples.
 * @returns {HTMLElement} the list item.
 */
function classChip(item, count) {
  return el("li", { class: "class-chip" }, classSwatch(item), el("span", { class: "class-chip-name", text: item.name }), el("span", { class: "muted", text: formatNumber(count) }));
}

/**
 * Make the "+N" of a long list: a button that opens a popover with the classes that did not fit (Esc closes it and
 * gives the focus back to the button).
 * @param {HTMLElement[]} rest - the chips that did not fit.
 * @returns {HTMLElement} the list item.
 */
function moreChips(rest) {
  const panelId = `chips-more-${Math.random().toString(36).slice(2, 8)}`;
  const label = t("ui.models.train.more_classes", { count: rest.length });
  const button = el("button", { type: "button", class: "chips-more-button", "aria-haspopup": "dialog", "aria-controls": panelId, "aria-label": label, text: `+${rest.length}` });
  const panel = el("div", { class: "chips-more-pop", id: panelId, role: "dialog", "aria-label": label, tabindex: "-1", hidden: true }, el("ul", { class: "class-chips" }, ...rest));
  const wrapper = el("li", { class: "chips-more" }, button, panel);
  createPopover({ wrapper, button, panel });
  button.addEventListener("click", () => {
    if (!panel.hidden) {
      panel.focus();
    }
  });
  return wrapper;
}

/**
 * Make the list of the examples per class, each with its swatch and name, the class with most examples first (equal
 * counts keep the order of the classes); past 12 classes it shows the first 12 and "+N".
 * @param {Array<{id: string, name: string, color: string}>} classes - the classes of the type.
 * @param {Object<string, number>} perClass - examples by class id.
 * @returns {HTMLElement} the list.
 */
export function examplesList(classes, perClass) {
  const counted = classes.filter((item) => (perClass[item.id] ?? 0) > 0);
  const items = counted.sort((a, b) => perClass[b.id] - perClass[a.id]).map((item) => classChip(item, perClass[item.id]));
  const shown = items.length > MAX_CHIPS ? [...items.slice(0, MAX_CHIPS), moreChips(items.slice(MAX_CHIPS))] : items;
  return el("ul", { class: "class-chips" }, ...shown);
}

/**
 * Keep the choice of the picker in the address without a new history entry (Back does not walk through clicks); the
 * address changes only while the Train tab is open, and only its own keys.
 * @param {string} projectId - the project.
 * @param {{group: string|null, network: string|null, size: string|null}} choice - the choice.
 */
function placeChoice(projectId, choice) {
  const query = readQuery(window.location.hash);
  const tab = parseHash(window.location.hash).tab;
  if (query.run || (tab && tab !== "train")) {
    return;
  }
  window.history.replaceState(window.history.state, "", modelsHref(projectId, "train", writeChoice(choice)));
}

/**
 * Draw the panel again after the choice changed and, for the anomaly type, read the learn state for the family
 * chosen (the Normal images it needs depend on it).
 * @param {Function} paint - draws the panel.
 * @param {{learn: Object|null, asked: string|null}} wired - the learn panel and the family last asked for.
 * @param {Object} picker - the model picker.
 * @param {Object} project - the project (its `type`).
 */
function followChoice(paint, wired, picker, project) {
  paint();
  const id = picker.family()?.id ?? null;
  if (project.type === "anomaly" && wired.learn !== null && id !== wired.asked) {
    wired.asked = id;
    wired.learn.refresh();
  }
}

/**
 * Create the panel.
 * @param {Object} ctx - what the page knows.
 * @param {{id: string, type: string, typeList: Array<Object>, classes: Array<Object>}} ctx.project - the project,
 *   its types and the one worked on.
 * @param {string} ctx.base - the type path of the API.
 * @param {Array<Object>} ctx.families - the family catalogue.
 * @param {Object} ctx.devices - the answer of `GET /api/devices`.
 * @param {Function} ctx.info - gives the last `{models, state}` of the type.
 * @param {Object|null} ctx.reference - the reference summary of the labels (`total`, `per_class`).
 * @param {number} ctx.inProgress - the images In progress (boxes, not complete): detection training leaves them out.
 * @param {AbortSignal} ctx.signal - aborted when the page is left.
 * @param {Object} ctx.feed - the runs feed.
 * @param {Function} ctx.reload - read the versions and the runs again.
 * @param {Function} ctx.openRuns - go to the Runs tab.
 * @returns {{element: HTMLElement, repaint: Function, adopt: Function}} the panel, a function that reads the examples
 *   again and draws it, and `adopt(job)`: follow a training job that was started before (the page was reloaded, or the
 *   person left Models and came back) so the card, the button and the versions behave as if it started here.
 */
export function createTrainPanel(ctx) {
  const { project, base, signal, feed } = ctx;
  const devices = ctx.devices;
  const auto = devices.auto;
  const usable = devices.ml_python.ok;
  let device = "auto";
  let watched = null;       // the job id of the training started here (its card stays after it ended)
  let stopWatching = null;
  let stopping = false;
  let failure = "";
  let queued = false;
  const view = { open: false };

  const wired = { learn: null, asked: null };  // the learn panel (made after the picker) and the family its state was read for
  const picker = createModelPicker({ type: project.type, families: ctx.families, state: ctx.info().state, kind: deviceKind(device, auto), onChange: () => followChoice(paint, wired, picker, project), onInstalled: ctx.restart, signal: ctx.signal, query: readQuery(window.location.hash), onPlace: (choice) => placeChoice(project.id, choice) });
  const learn = createLearnPanel({
    projectId: project.id,
    type: project.type,
    signal,
    onLearned: () => ctx.reload(),
    onOpenVersion: (number) => ctx.openVersion(number),
    getBlock: () => (picker.family() === null ? t("ui.models.picker.none_usable") : ""),
    primary: true,
    compact: true,
    autoLearn: true,
    getOptions: () => {
      const choice = picker.choice();
      const values = Object.fromEntries(Object.entries({ ...choice.defaults, ...choice.params }).filter(([name]) => MEMORY_FIELDS.includes(name)));
      return { family: choice.family ?? undefined, variant: choice.variant, device, params: project.type === "anomaly" ? choice.params : undefined, head: values.head ?? "auto", no_orientation: values.no_orientation ?? false, symmetries: values.symmetries ?? 4 };
    },
  });

  wired.learn = learn;
  const memoryHost = el("div", { class: "train-learn" }, learn.card);
  const examples = el("div", { class: "side-block" });
  const reference = el("p", { class: "muted" });
  const leftOut = el("p", { class: "muted", hidden: true });
  const consent = el("p", { class: "muted side-note" });
  const start = el("button", { type: "button", class: "btn btn-primary", id: "train-start", onclick: () => train(false) }, icon("sparkle"), el("span"));
  const error = el("p", { class: "field-error", role: "alert" });
  const problem = el("div", { class: "notice notice-warn", hidden: true }, el("p", { role: "alert" }));
  const examplesTitle = el("h3", { class: "side-label", text: t("ui.models.train.examples") });
  // a type of boxes trains in a job: its "Learn again on its own" row lives here, outside the card of the memory families
  const boxAuto = createAutoLearnRow({ base: typePath(project.id, project.type), signal, onSaved: () => ctx.reload(), onOpenVersions: (number) => ctx.openVersion(number), onLearnOnce: () => train(false), images: true });
  const deviceBar = el("div", { class: "segmented", role: "radiogroup", "aria-labelledby": "train-device-label" });
  const deviceWhy = el("div", { class: "sr-only" });
  deviceBar.addEventListener("keydown", (event) => {
    const buttons = [...deviceBar.querySelectorAll("button:not([aria-disabled='true'])")];
    const target = radioMove(buttons.length, buttons.indexOf(document.activeElement), event.key);
    if (target !== null && buttons.length > 0) {
      event.preventDefault();
      buttons[target].click();
      deviceBar.querySelector('[aria-checked="true"]')?.focus();
    }
  });
  const deviceHelp = el("p", { class: "muted field-help", id: "train-device-help", text: t("ui.models.train.device_help") });
  const pace = el("p", { class: "muted field-help", id: "train-pace", hidden: true });

  /**
   * Choose the device the run asks for (Automatic, CPU or GPU) and move the defaults of the picker to its kind.
   * @param {string} value - "auto" or a device id.
   */
  function chooseDevice(value) {
    device = value;
    picker.setDevice(deviceKind(device, auto));
    paint();
  }

  /**
   * Draw the three choices again for the family chosen: the ones it cannot use stay in the group with
   * `aria-disabled`, the reason in a tooltip and in a description the screen reader reads.
   */
  function drawDevice() {
    const options = deviceOptions(devices.devices, picker.family());
    const current = options.find((item) => item.value === device && item.reason === null);
    if (!current) {
      device = "auto";
    }
    deviceWhy.replaceChildren(...options.filter((item) => item.reason).map((item) => el("span", { id: `train-device-${item.key}-why`, text: t(item.reason) })));
    deviceBar.replaceChildren(...options.map((item) => {
      const label = t(`ui.models.device.${item.key}`);
      const on = item.value === device && item.reason === null;
      const button = el("button", { type: "button", role: "radio", "data-device": item.key, "aria-checked": String(on), "aria-disabled": item.reason ? "true" : null, "aria-describedby": item.reason ? `train-device-${item.key}-why` : null, tabindex: on ? "0" : "-1", title: item.reason ? t(item.reason) : "", text: label, onclick: () => (on || item.reason ? undefined : chooseDevice(item.value)) });
      return button;
    }));
    picker.setDevice(deviceKind(device, auto));
    deviceHelp.textContent = t(device === "auto" ? "ui.models.train.device_help" : deviceKind(device, auto) === "cpu" ? "ui.models.train.device_help_cpu" : "ui.models.train.device_help_gpu");
  }

  /**
   * Say when a training is long on the device chosen (a family marked slow for that kind of device) and how long it may take, from
   * the earlier trainings of this project with the same family, variant and kind of device.
   * @param {number} images - the images (or examples) the run will learn from.
   */
  function drawPace(images) {
    const family = picker.family();
    const kind = deviceKind(device, auto);
    const choice = picker.choice();
    const epochs = Number(choice.params.epochs ?? choice.defaults.epochs ?? 0);
    const rate = fine() ? pastRate(feed.runs(), { family: family?.id ?? null, variant: choice.variant, kind, auto }) : null;
    const seconds = estimateSeconds(rate, images, epochs);
    const slow = fine() && family?.devices?.[kind] === "slow";
    const parts = [slow ? t(kind === "cpu" ? "ui.models.train.slow_cpu" : "ui.models.train.slow_device") : "", seconds !== null ? t("ui.models.train.estimate", { duration: formatDuration(seconds) }) : slow ? t("ui.models.train.estimate_later") : ""];
    pace.textContent = parts.filter(Boolean).join(" ");
    pace.hidden = pace.textContent === "";
    pace.className = slow ? "notice-inline field-help" : "muted field-help";
  }
  const side = el("aside", { class: "train-side", "aria-labelledby": "train-side-title" }, el("h2", { id: "train-side-title", text: t("ui.models.train.this_run") }), problem, examplesTitle, examples, reference, leftOut, el("div", { class: "field" }, el("span", { class: "field-label", id: "train-device-label", text: t("ui.models.train.device") }), deviceBar, deviceWhy, deviceHelp, pace), consent, memoryHost, boxAuto.element, el("div", { class: "side-actions" }, start, learn.button, error));
  const run = el("section", { class: "train-run", "aria-live": "polite" });
  const element = el("div", { class: "train" }, el("div", { class: "train-layout" }, picker.element, side), run);

  /**
   * Say whether the chosen family runs as a training job with its own run card (fine-tuning, or a detection family
   * whose learning runs in a worker, such as matching by example) or learns at once.
   * @returns {boolean} true for a family that runs as a training job.
   */
  function fine() {
    return runsAsTraining(picker.family());
  }

  /**
   * Find the run to show: the one started here, else the one running, else the newest started here.
   * @returns {Object|null} a run of the feed.
   */
  function shownRun() {
    const runs = feed.runs().filter((item) => item.kind !== "memory");  // a learning from examples has its own card
    return runs.find((item) => item.job === watched) ?? runs.find((item) => item.state === "running") ?? null;
  }

  /**
   * Draw the side column and the run card.
   */
  function paint() {
    drawDevice();
    const info = ctx.info();
    const family = picker.family();
    const total = Object.values(info.state.per_class).reduce((sum, count) => sum + count, 0);
    const shapes = info.state.unit === OBJECTS_UNIT;
    const boxes = info.state.unit === BOXES_UNIT || shapes;  // the examples are objects drawn on images
    const words = shapes ? OBJECT_WORDS : boxes ? BOX_WORDS : EXAMPLE_WORDS;
    examplesTitle.textContent = t(words.title);
    examples.replaceChildren(total > 0 ? examplesList(project.classes, info.state.per_class) : el("p", { class: "muted", text: t(words.none) }));
    examples.prepend(el("p", { class: "side-count", text: t(words.count, { count: total, shown: formatNumber(total), images: formatNumber(info.state.support) }) }));
    if (fine() && info.state.latest !== null) {
      const again = boxes ? t("ui.models.train.again_images", { count: info.state.new_since_last, model: info.state.latest }) : t("ui.learn.again.text", { count: info.state.new_since_last, model: info.state.latest });
      examples.children[0].after(el("p", { class: "muted", text: info.state.new_since_last > 0 ? again : t(boxes ? "ui.models.train.again_none_images" : "ui.learn.again.none", { model: info.state.latest }) }));
    }
    const ref = ctx.reference;
    reference.replaceChildren(...(ref && ref.total > 0 ? [t("ui.models.train.reference", { count: ref.total, shown: formatNumber(ref.total) })] : [t("ui.models.train.no_reference"), " ", reserveLink()]));
    leftOut.hidden = !(ctx.inProgress > 0);
    leftOut.replaceChildren(t("ui.models.train.in_progress", { count: ctx.inProgress, shown: formatNumber(ctx.inProgress) }), " ", el("button", { type: "button", class: "btn btn-link btn-sm", text: t("ui.models.train.in_progress_show"), onclick: () => {
      requestFilter(project.id, { kind: "status", classIds: [], status: ["in_progress"] });
      window.location.hash = `#/p/${project.id}/data`;
    } }));
    problem.hidden = usable;
    if (!usable) {
      problem.firstElementChild.textContent = codeText(devices.ml_python.error_code ?? "ml_python_unavailable", devices.ml_python.error_params ?? {});
    }
    consent.textContent = family && family.variants.length > 0 && family.licence?.weights !== "none" ? t("ui.models.train.consent", { licence: family.licence?.weights ?? "", code: family.licence?.code ?? "" }) : "";
    const blocked = !usable || family === null || queued || feed.runs().some((item) => item.state === "running");
    memoryHost.hidden = fine();
    // a training run has its own "Learn again on its own" row: the card of the memory families (with its own row) stays out of the page
    if (fine() === memoryHost.contains(learn.card)) {
      memoryHost.replaceChildren(...(fine() ? [] : [learn.card]));
    }
    start.hidden = !fine();
    learn.button.hidden = fine();
    start.disabled = blocked || total === 0;  // nothing to learn from: no weights question, the card says why
    start.title = total === 0 ? t(words.none) : "";
    start.querySelector("span").textContent = t(words.start, { count: total, shown: formatNumber(total) });
    drawPace(boxes ? info.state.support : total);
    boxAuto.update(boxes && fine() ? info.state.auto ?? null : null);
    boxAuto.refreshTexts();
    learn.refreshTexts();
    error.textContent = failure;
    paintRun();
  }

  /**
   * Draw the card of the run that goes on (or the sentence that says there is none).
   */
  function paintRun() {
    if (!fine() && shownRun() === null) {
      run.replaceChildren();
      return;
    }
    const found = shownRun();
    if (found) {
      const family = ctx.families.find((item) => item.id === found.family);
      const card = found.model ? ctx.info().models.find((item) => item.number === found.model) ?? null : null;
      run.replaceChildren(el("h2", { text: t("ui.models.train.run_title") }), drawRunDetail(found, { family, now: Date.now(), view, stopping, onCancel: () => cancel(found.job), onOpenModel: ctx.openVersion, hasModel: () => found.model_exists !== false, card, dataHref: reserveHref() }));
    } else if (queued) {
      run.replaceChildren(el("h2", { text: t("ui.models.train.run_title") }), el("p", { class: "muted", role: "status", text: t("ui.models.train.queued") }));
    } else {
      const runs = feed.runs();
      const others = runs.filter((item) => item.family !== picker.family()?.id).length;
      const text = others > 0 && others === runs.length ? t("ui.models.train.run_empty_others", { count: others, n: others }) : t("ui.models.train.run_empty");
      run.replaceChildren(el("h2", { text: t("ui.models.train.run_title") }), el("p", { class: "muted", text }), el("button", { type: "button", class: "btn btn-link", text: t("ui.models.train.all_runs"), onclick: () => ctx.openRuns() }));
    }
  }

  /**
   * Ask a running training to stop (it keeps the epochs it finished).
   * @param {string} job - the job id of the run.
   */
  async function cancel(job) {
    stopping = true;
    paintRun();
    try {
      await api(`/api/jobs/${job}/cancel`, { method: "POST", quiet: true });
    } catch (cause) {
      /* the job may have ended in the meantime: the feed shows how */
    }
  }

  /**
   * Follow the queued job until it ends, then tell what happened.
   * @param {Object} job - the job the API answered.
   * @returns {Promise<void>} resolves when the training ended or the page was left.
   */
  async function follow(job) {
    watched = job.id;
    queued = true;
    stopping = false;
    stopWatching = feed.watch();
    paint();
    const ended = await pollJob(job.id, () => undefined, signal);
    stopWatching();
    queued = false;
    if (signal.aborted || ended === null) {
      return;
    }
    await feed.refresh();
    await ctx.reload();
    if (ended.state === "failed") {
      failure = codeText(ended.error_code ?? "unknown", ended.error_params ?? {});
    } else if (ended.state === "cancelled") {
      showToast(t("ui.models.train.cancelled"), { kind: "info" });
    } else if (ended.state === "done") {
      const model = ended.result?.model ?? "";
      const pinned = ctx.info().current ?? null;  // a version made current earlier keeps the suggestions
      const levels = ended.result?.levels ?? null;  // boxes only: the boxes it suggested, by level
      const none = levels !== null && Object.values(levels).every((count) => count === 0);
      if (pinned !== null && pinned !== model) {
        showToast(t("ui.models.train.done_pinned", { model, current: pinned }), { kind: "ok" });
      } else if (none) {
        showToast(SHAPE_TYPES.has(project.type) ? t("ui.models.train.done_no_objects", { model }) : t("ui.models.train.done_no_boxes", { model }), { kind: "info" });
      } else {
        showToast(t("ui.models.train.done", { model }), { kind: "ok" });
      }
    }
    paint();
  }

  /**
   * Start the training. When the pretrained weights of the variant are not downloaded yet, the consent
   * dialog is shown first and the request is sent only after the person agreed (the server's answer
   * `weights_consent_required` is still handled, for weights that went away meanwhile).
   * @param {boolean} agreed - the person already agreed to the download.
   * @returns {Promise<void>} resolves when the job ended or was refused.
   */
  async function train(agreed) {
    failure = "";
    if (!picker.valid()) {
      return;
    }
    const choice = picker.choice();
    const weights = picker.family()?.variants.find((item) => item.id === choice.variant)?.weights ?? null;
    if (!agreed && weights && !weights.cached) {
      if (!(await askConsent(weights, "ui.models.train.consent_accept", variantLabel(ctx.families, choice.family, choice.variant)))) {
        return;
      }
      agreed = true;
    }
    queued = true;
    paint();
    try {
      const job = await api(`${base}/train`, { method: "POST", body: { family: choice.family, variant: choice.variant, device, params: choice.params, consent: agreed }, quiet: true });
      if (weights && agreed) {
        weights.cached = true;  // the download is queued with the job: the next run does not ask again
      }
      await follow(job);
    } catch (cause) {
      queued = false;
      if (cause instanceof ApiError && cause.code === "weights_consent_required") {
        paint();
        if (await askConsent(cause.params, "ui.models.train.consent_accept", variantLabel(ctx.families, choice.family, choice.variant))) {
          await train(true);
        }
        return;
      }
      failure = cause instanceof ApiError ? errorText(cause) : String(cause);
      paint();
    }
  }

  feed.subscribe(() => paintRun());
  paint();
  return {
    element,
    repaint: () => {
      learn.refresh();
      paint();
    },
    adopt: (job) => (watched === null ? follow(job) : Promise.resolve()),
  };
}
