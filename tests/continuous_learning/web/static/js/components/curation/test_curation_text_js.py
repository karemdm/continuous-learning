from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "curation", "curation-text.js")

LAST = "excluded"  # the tenth check
CHECKS = [
    *"leaks duplicates similar mislabels unusable odd exposure blurry picks".split(),
    LAST,
]


@needs_node
def test_every_check_has_a_label_a_find_line_and_a_help_keyed_by_its_name():
    shown = node_json(
        MODULE,
        "checkLabel, checkFind, checkHelp",
        "CHECKS.map((c) => [checkLabel(c), checkFind(c), checkHelp(c)])".replace("CHECKS", str(CHECKS)),
    )
    for check, (label, find, help_text) in zip(CHECKS, shown, strict=True):
        assert label == f"ui.curation.check.{check}"
        assert find == f"ui.curation.find.{check}"
        assert help_text == f"ui.curation.help.{check}"


@needs_node
def test_a_check_with_more_to_say_has_its_detail_by_name_and_the_others_none():
    shown = node_json(
        MODULE,
        "checkMore",
        f"{CHECKS}.map((c) => checkMore(c))".replace("'", '"'),
    )
    for check, detail in zip(CHECKS, shown, strict=True):
        assert detail == (None if check in ("leaks", "unusable") else f"ui.curation.more.{check}")


@needs_node
def test_roles_reasons_and_measures_are_translated_by_name():
    shown = node_json(
        MODULE,
        "roleLabel, reasonLabel, measureLabel",
        """({
            roles: ["taught", "measure", "unlabeled"].map(roleLabel),
            reasons: ["duplicate", "blurry", "unusable", "off_topic", "other"].map(reasonLabel),
            measures: ["sharpness", "brightness", "contrast", "aspect"].map(measureLabel),
        })""",
    )
    assert shown["roles"] == [
        "ui.curation.role.taught",
        "ui.curation.role.measure",
        "ui.curation.role.unlabeled",
    ]
    assert shown["reasons"][3] == "ui.curation.reason.off_topic"
    assert len(shown["reasons"]) == 5
    assert shown["measures"][3] == "ui.curation.measure.aspect"


@needs_node
def test_a_name_that_is_not_known_gives_no_text():
    shown = node_json(
        MODULE,
        "checkLabel, roleLabel, reasonLabel, measureLabel",
        '[checkLabel("nope"), roleLabel("nope"), reasonLabel("nope"), measureLabel("nope")]'
        ".map((v) => v === undefined ? 'none' : v)",
    )
    assert shown == ["none"] * 4
