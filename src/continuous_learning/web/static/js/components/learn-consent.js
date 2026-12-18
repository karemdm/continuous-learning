/**
 * The question asked before something is downloaded: the weights of a model or an example project, with its
 * licence, source, size and where it is kept.
 * @module components/learn-consent
 */

import { licenceAcceptance } from "./licence-accept.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatSize } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { licenceName } from "../shell/families.js";

/** The area of the texts of the consent dialog for each thing that can be downloaded. */
const CONSENT_AREA = { weights: "learn", example: "example" };

/**
 * The line of the dialog for a part of the texts of the consent.
 * @param {string} what - what is downloaded (`weights` or `example`).
 * @param {string} part - the end of the text key.
 * @param {Object} [values] - the values of the text.
 * @returns {string} the text.
 */
function consentText(what, part, values = {}) {
  return t(`ui.${CONSENT_AREA[what]}.consent.${part}`, values);
}

/**
 * The facts listed in the dialog: licence, source, size, where it is kept and that it is private.
 * @param {Object} params - the parameters of `askConsent`.
 * @param {string} what - what is downloaded.
 * @returns {Array<HTMLElement>} the list items.
 */
function consentFacts(params, what) {
  const text = (part, values) => consentText(what, part, values);
  const facts = [el("li", { text: text("licence", { licence: licenceName(params.licence) }) })];
  if (params.source) {
    facts.push(el("li", { text: text("source", { source: params.source }) }));
  }
  if (params.bytes > 0) {
    facts.push(el("li", { text: text("size", { size: formatSize(params.bytes) }) }));
  }
  facts.push(el("li", { text: text("where") }), el("li", { text: text("private") }));
  return facts;
}

/**
 * The button that agrees: a non-commercial licence needs its box ticked first.
 * @param {{answered: boolean, licence: Object, resolve: Function}} state - the question being asked.
 * @returns {boolean} the result of resolving, or false while the licence is not accepted.
 */
function agree(state) {
  state.answered = state.licence.accepted();
  return state.answered ? state.resolve(true) : false;
}

/**
 * Answer "no" when the dialog was closed without agreeing.
 * @param {{answered: boolean, resolve: Function}} state - the question being asked.
 */
function declineIfOpen(state) {
  if (!state.answered) {
    state.resolve(false);
  }
}

/**
 * Open the consent dialog of a question.
 * @param {Object} params - the parameters of `askConsent`.
 * @param {string} accept - the text key of the button that agrees.
 * @param {string} name - the name of what is downloaded.
 * @param {string} what - what is downloaded.
 * @param {Function} resolve - settles the promise of the question.
 */
function openConsent(params, accept, name, what, resolve) {
  const state = { answered: false, licence: licenceAcceptance(params), resolve };
  openDialog({
    title: consentText(what, "title"),
    body: el(
      "div",
      { class: "form" },
      el("p", { text: consentText(what, "body", { name: name || params.label || `${params.component} ${params.variant}` }) }),
      el("ul", { class: "learn-consent-facts" }, ...consentFacts(params, what)),
      ...state.licence.nodes,
    ),
    actions: [{ label: t(accept), kind: "primary", onClick: () => agree(state) }],
    onClose: () => declineIfOpen(state),
  });
}

/**
 * Ask whether something may be downloaded (the weights of a model, or an example project); the texts come from `what`.
 * @param {Object} params - `{licence}` and, for the weights, `{component, variant}` of `weights_consent_required` (with
 *   `non_commercial`, the licence must be accepted: `licence-accept.js`) or, for an example, `{source}`.
 * @param {string} [accept] - the text key of the button that agrees ("Download and learn" by default).
 * @param {string} [name] - the name of what is downloaded as the person knows it (the family size label, the name of
 *   the example); the name the server sent (`params.label`) is written when it is empty, and the ids when there is none.
 * @param {string} [what] - what is downloaded, `weights` or `example`: it picks the texts (`ui.<area>.consent.title`,
 *   `body`, `licence`, `where`, `private` and, when `params.source` is given, `source`).
 * @returns {Promise<boolean>} true when the person agreed.
 */
export function askConsent(params, accept = "ui.learn.consent.accept", name = "", what = "weights") {
  return new Promise((resolve) => openConsent(params, accept, name, what, resolve));
}
