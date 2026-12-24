/**
 * The question asked before something is downloaded: the weights of a model or an example project, with its
 * licence, source and where it is kept.
 * @module components/learn-consent
 */

import { licenceAcceptance } from "./licence-accept.js";
import { askDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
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
 * The facts listed in the dialog: licence, source, where it is kept and that it is private.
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
  facts.push(el("li", { text: text("where") }), el("li", { text: text("private") }));
  return facts;
}

/**
 * Ask whether something may be downloaded (the weights of a model, or an example project); the texts come from `what`.
 * A non-commercial licence needs its box ticked before the button agrees.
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
  const licence = licenceAcceptance(params);
  return askDialog({
    title: consentText(what, "title"),
    body: el(
      "div",
      { class: "form" },
      el("p", { text: consentText(what, "body", { name: name || params.label || `${params.component} ${params.variant}` }) }),
      el("ul", { class: "learn-consent-facts" }, ...consentFacts(params, what)),
      ...licence.nodes,
    ),
    action: { label: t(accept), kind: "primary" },
    answer: () => licence.accepted(),
  });
}
