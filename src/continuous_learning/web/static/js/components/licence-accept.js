/**
 * The explicit acceptance of a licence that allows research and other non-commercial use only (the model code and the
 * weights of DEIMv2), added to the consent dialog of a download: what the licence allows, a link to its text, and a
 * check box the person ticks before the download can start. The browser remembers the acceptance for the component, so
 * the next size of the same family says the licence was accepted instead of asking again. Other licences add nothing.
 * @module components/licence-accept
 */
import { el } from "../shell/dom.js";
import { licenceName } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";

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
 * Give the key of the remembered acceptance of a licence: one per component (every size of a family shares it).
 * @param {Object} params - the values of `weights_consent_required`.
 * @returns {string} the key of the setting.
 */
function acceptedKey(params) {
  return `licence_accepted.${params.component ?? ""}.${params.licence ?? ""}`;
}

/**
 * Tell whether the person ticked the box (and remember it); if not, say it is needed and move the focus to it.
 * @param {string} key - the key of the remembered acceptance.
 * @param {HTMLInputElement} box - the check box.
 * @param {HTMLElement} hint - the line that says the box is needed.
 * @returns {boolean} true when the box is ticked.
 */
function boxTicked(key, box, hint) {
  if (box.checked) {
    hint.textContent = "";
    writeSetting(key, "1");
    return true;
  }
  hint.textContent = t("ui.licence_accept.needed");
  box.focus();
  return false;
}

/**
 * Build the acceptance of a non-commercial licence for the consent dialog.
 * @param {Object} params - the values of `weights_consent_required`: `non_commercial`, `licence_url`, `licence` and
 *   `component`.
 * @returns {{nodes: Array<HTMLElement>, accepted: Function}} the blocks to add to the dialog (none when the licence
 *   has no such terms, only the terms when this browser accepted them for the component before) and the check the button that agrees runs first (true when the download may start).
 */
export function licenceAcceptance(params) {
  if (!params?.non_commercial) {
    return { nodes: [], accepted: alwaysAccepted };
  }
  const key = acceptedKey(params);
  const before = readSetting(key) === "1";
  const terms = el(
    "p",
    { class: "licence-terms" },
    el("span", { text: t(before ? "ui.licence_accept.accepted" : "ui.licence_accept.terms", { licence: licenceName(params.licence ?? "") }) }),
    " ",
    el("a", { href: params.licence_url, target: "_blank", rel: "noopener noreferrer", text: t("ui.licence_accept.read") }),
  );
  if (before) {
    return { nodes: [terms], accepted: alwaysAccepted };
  }
  const box = el("input", { type: "checkbox", id: BOX_ID, "aria-describedby": HINT_ID });
  const label = el("label", { class: "check", for: BOX_ID }, box, el("span", { text: t("ui.licence_accept.box") }));
  const hint = el("p", { class: "field-error", id: HINT_ID, role: "alert" });
  return { nodes: [terms, label, hint], accepted: boxTicked.bind(null, key, box, hint) };
}
