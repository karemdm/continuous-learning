/**
 * The explicit acceptance of a licence that allows research and other non-commercial use only (the model code and the
 * weights of DEIMv2), added to the consent dialog of a download: what the licence allows, a link to its text, and a
 * check box the person ticks before the download can start. Other licences add nothing.
 */
import { el } from "../shell/dom.js";
import { licenceName } from "../shell/families.js";
import { t } from "../shell/i18n.js";

const BOX_ID = "licence-accept";
const HINT_ID = "licence-accept-hint";

/**
 * Tell that no acceptance is needed.
 * @returns {boolean} always true.
 */
function alwaysAccepted() {
  return true;
}

/**
 * Tell whether the person ticked the box; if not, say it is needed and move the focus to it.
 * @param {HTMLInputElement} box - the check box.
 * @param {HTMLElement} hint - the line that says the box is needed.
 * @returns {boolean} true when the box is ticked.
 */
function boxTicked(box, hint) {
  if (box.checked) {
    hint.textContent = "";
    return true;
  }
  hint.textContent = t("ui.licence_accept.needed");
  box.focus();
  return false;
}

/**
 * Build the acceptance of a non-commercial licence for the consent dialog.
 * @param {Object} params - the values of `weights_consent_required`: `non_commercial`, `licence_url` and `licence`.
 * @returns {{nodes: Array<HTMLElement>, accepted: Function}} the blocks to add to the dialog (none when the licence
 *   has no such terms) and the check the button that agrees runs first (true when the download may start).
 */
export function licenceAcceptance(params) {
  if (!params?.non_commercial) {
    return { nodes: [], accepted: alwaysAccepted };
  }
  const box = el("input", { type: "checkbox", id: BOX_ID, "aria-describedby": HINT_ID });
  const terms = el(
    "p",
    { class: "licence-terms" },
    el("span", { text: t("ui.licence_accept.terms", { licence: licenceName(params.licence ?? "") }) }),
    " ",
    el("a", { href: params.licence_url, target: "_blank", rel: "noopener noreferrer", text: t("ui.licence_accept.read") }),
  );
  const label = el("label", { class: "check", for: BOX_ID }, box, el("span", { text: t("ui.licence_accept.box") }));
  const hint = el("p", { class: "field-error", id: HINT_ID, role: "alert" });
  return { nodes: [terms, label, hint], accepted: boxTicked.bind(null, box, hint) };
}
