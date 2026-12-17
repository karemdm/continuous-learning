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
 * Ask whether something may be downloaded (the weights of a model, or an example project); the texts come from `what`.
 * @param {Object} params - `{licence}` and, for the weights, `{component, variant}` of `weights_consent_required` (with
 *   `non_commercial`, the licence must be accepted: `licence-accept.js`) or, for an example, `{source}`.
 * @param {string} [accept] - the text key of the button that agrees ("Download and learn" by default).
 * @param {string} [name] - the name of what is downloaded as the person knows it (the family size label, the name of
 *   the example); the internal component and variant are written when it is empty.
 * @param {string} [what] - what is downloaded, `weights` or `example`: it picks the texts (`ui.<area>.consent.title`,
 *   `body`, `licence`, `where`, `private` and, when `params.source` is given, `source`).
 * @returns {Promise<boolean>} true when the person agreed.
 */
export function askConsent(params, accept = "ui.learn.consent.accept", name = "", what = "weights") {
  return new Promise((resolve) => {
    let answered = false;
    const text = (part, values = {}) => t(`ui.${CONSENT_AREA[what]}.consent.${part}`, values);
    const facts = [el("li", { text: text("licence", { licence: licenceName(params.licence) }) })];
    if (params.source) {
      facts.push(el("li", { text: text("source", { source: params.source }) }));
    }
    if (params.bytes > 0) {
      facts.push(el("li", { text: text("size", { size: formatSize(params.bytes) }) }));
    }
    facts.push(el("li", { text: text("where") }), el("li", { text: text("private") }));
    const licence = licenceAcceptance(params);
    openDialog({
      title: text("title"),
      body: el(
        "div",
        { class: "form" },
        el("p", { text: text("body", { name: name || `${params.component} ${params.variant}` }) }),
        el("ul", { class: "learn-consent-facts" }, ...facts),
        ...licence.nodes,
      ),
      actions: [
        {
          label: t(accept),
          kind: "primary",
          onClick: () => {
            answered = licence.accepted();  // a non-commercial licence needs its box ticked first
            return answered ? resolve(true) : false;
          },
        },
      ],
      onClose: () => {
        if (!answered) {
          resolve(false);
        }
      },
    });
  });
}
