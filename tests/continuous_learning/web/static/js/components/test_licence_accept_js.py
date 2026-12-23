# ruff: noqa: E501 (lines of JavaScript)
"""The acceptance of a non-commercial licence in the consent dialog of a download."""

import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "licence-accept.js")
CONSENT_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "learn-consent.js").as_uri())


@needs_node
def test_only_a_non_commercial_licence_adds_its_terms_a_link_and_a_box_that_must_be_ticked():
    shown = dom_run(
        MODULE,
        """
        const plain = mod.licenceAcceptance({ licence: "MIT" });
        const strict = mod.licenceAcceptance({ non_commercial: true, licence: "CC BY-NC", licence_url: "https://x.test/l" });
        document.body.append(...strict.nodes);
        const box = document.querySelector("input");
        const link = document.querySelector("a");
        const hint = document.querySelector("#licence-accept-hint");
        const refused = strict.accepted();
        const out = { plain: [plain.nodes.length, plain.accepted()], refused, hint: hint.textContent,
          focused: document.activeElement === box, link: ["href", "target", "rel"].map((name) => link.getAttribute(name)),
          box: [box.type, box.id, box.getAttribute("aria-describedby"), hint.getAttribute("role")] };
        box.checked = true;
        out.ticked = [strict.accepted(), hint.textContent];
        return out;
        """,
    )
    assert shown["plain"] == [0, True]
    assert shown["refused"] is False and shown["focused"] is True
    assert shown["hint"] == "ui.licence_accept.needed"
    assert shown["link"] == ["https://x.test/l", "_blank", "noopener noreferrer"]
    assert shown["box"] == ["checkbox", "licence-accept", "licence-accept-hint", "alert"]
    assert shown["ticked"] == [True, ""]


@needs_node
def test_the_consent_dialog_keeps_itself_open_until_the_licence_is_accepted():
    shown = dom_run(
        MODULE,
        "const { askConsent } = await import("
        + CONSENT_URL
        + """);
        const answer = askConsent({ non_commercial: true, licence: "x", licence_url: "https://x.test/l", component: "c", variant: "s" });
        const dialog = document.querySelector("dialog");
        const agree = dialog.querySelector(".dialog-foot .btn-primary");
        agree.click();
        await tick();
        const kept = [dialog.open, dialog.isConnected, dialog.querySelector("#licence-accept-hint").textContent];
        dialog.querySelector("#licence-accept").checked = true;
        agree.click();
        const answered = await answer;
        await tick();
        return { kept, answer: answered, open: dialog.open };
        """,
    )
    assert shown["kept"] == [True, True, "ui.licence_accept.needed"]
    assert shown["answer"] is True and shown["open"] is False


@needs_node
def test_an_accepted_licence_is_not_asked_again_for_another_size_of_the_same_component():
    shown = dom_run(
        MODULE,
        """
        const params = (component) => ({ non_commercial: true, licence: "L", licence_url: "https://x.test/l", component });
        const first = mod.licenceAcceptance(params("deimv2"));
        document.body.append(...first.nodes);
        document.querySelector("input").checked = true;
        first.accepted();
        const again = mod.licenceAcceptance(params("deimv2"));
        const other = mod.licenceAcceptance(params("other"));
        return { again: [again.nodes.length, again.accepted(), again.nodes[0].textContent], other: other.nodes.length };
        """,
    )
    assert shown["again"][:2] == [1, True] and shown["again"][2].startswith("ui.licence_accept.accepted")
    assert shown["other"] == 3


def test_the_words_of_the_acceptance_exist_in_both_languages():
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for part in ("terms", "accepted", "read", "box", "needed"):
            assert texts[f"ui.licence_accept.{part}"]
        assert "{licence}" in texts["ui.licence_accept.terms"]
