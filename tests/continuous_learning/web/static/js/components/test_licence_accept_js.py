"""The acceptance of a non-commercial licence in the consent dialog of a download."""

import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_only_a_non_commercial_licence_adds_its_terms_a_link_and_a_box_that_must_be_ticked():
    script = read_static("js", "components", "licence-accept.js")
    assert "if (!params?.non_commercial) {\n    return { nodes: [], accepted: alwaysAccepted };" in script
    assert 'href: params.licence_url, target: "_blank", rel: "noopener noreferrer"' in script
    assert 'el("input", { type: "checkbox", id: BOX_ID, "aria-describedby": HINT_ID })' in script
    assert "if (box.checked) {" in script and "box.focus();\n  return false;" in script


def test_the_consent_dialog_keeps_itself_open_until_the_licence_is_accepted():
    panel = read_static("js", "components", "learn-consent.js")
    assert "const licence = licenceAcceptance(params);" in panel and "...licence.nodes," in panel
    assert "answered = licence.accepted();" in panel and "return answered ? resolve(true) : false;" in panel


def test_the_words_of_the_acceptance_exist_in_both_languages():
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for part in ("terms", "read", "box", "needed"):
            assert texts[f"ui.licence_accept.{part}"]
        assert "{licence}" in texts["ui.licence_accept.terms"]
