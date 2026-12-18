"""The pt and en texts have the same keys and the same placeholders, and cover every error code."""

import json
import re
from pathlib import Path

from continuous_learning.core.errors import ERROR_CODES, LANGUAGES
from continuous_learning.ml.catalog.families import GROUPS

I18N = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "i18n"
PLACEHOLDER = re.compile(r"\{(\w+)\}")
# the start of an inline choice of words by a count, ``{name:one|other}``
CHOICE_NAME = re.compile(r"\{\w+:")


def load(lang: str) -> dict[str, str]:
    return json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))


def test_no_key_is_written_twice_in_a_language():
    # json.loads keeps the last of two equal keys, so the first text would be lost without a word
    for lang in LANGUAGES:
        pairs = json.loads(
            (I18N / f"{lang}.json").read_text(encoding="utf-8"), object_pairs_hook=lambda items: items
        )
        keys = [key for key, _ in pairs]
        assert sorted({key for key in keys if keys.count(key) > 1}) == [], lang


def test_pt_and_en_have_the_same_keys():
    pt, en = load("pt"), load("en")
    assert sorted(set(pt) ^ set(en)) == []


def test_every_registered_error_code_has_a_text_in_both_languages():
    for lang in LANGUAGES:
        texts = load(lang)
        missing = sorted(code for code in ERROR_CODES if not texts.get(f"error.{code}"))
        assert not missing, f"{lang}: no text for {missing}"


def test_every_error_text_belongs_to_a_registered_code():
    for lang in LANGUAGES:
        keys = {key for key in load(lang) if key.startswith("error.")}
        assert keys == {f"error.{code}" for code in ERROR_CODES}


def test_placeholders_are_identical_in_pt_and_en():
    pt, en = load("pt"), load("en")
    differing = {
        key: (sorted(set(PLACEHOLDER.findall(pt[key]))), sorted(set(PLACEHOLDER.findall(en[key]))))
        for key in pt.keys() & en.keys()
        if set(PLACEHOLDER.findall(pt[key])) != set(PLACEHOLDER.findall(en[key]))
    }
    assert not differing, f"placeholders differ: {differing}"


def test_texts_are_not_empty():
    for lang in LANGUAGES:
        assert all(text.strip() for text in load(lang).values())


WEB = I18N.parent / "web"
USED_KEY = re.compile(r"""["']((?:ui|area)\.[a-z_.]+[a-z_])["']""")
TEMPLATE_KEY = re.compile(
    r"""t\[["']((?:ui|area)\.[a-z_.]+[a-z_])["']\]|data-i18n(?:-[a-z-]+)?="((?:ui|area)\.[a-z_.]+)\""""
)
PLURAL_FORMS = ("zero", "one", "other")
AREAS = ("projects", "overview", "data", "label", "models", "evaluate", "settings")


def test_every_area_has_a_name_in_both_languages():
    for lang in LANGUAGES:
        texts = load(lang)
        assert all(texts.get(f"area.{area}") for area in AREAS), lang


def test_ui_and_area_keys_exist_only_with_the_two_known_prefixes():
    for lang in LANGUAGES:
        for key in load(lang):
            assert key.split(".")[0] in {"error", "ui", "area"}, f"{lang}: unknown prefix in {key}"


def test_plural_texts_have_the_other_form():
    for lang in LANGUAGES:
        texts = load(lang)
        bases = {key.rsplit(".", 1)[0] for key in texts if key.rsplit(".", 1)[-1] in PLURAL_FORMS}
        missing = sorted(base for base in bases if f"{base}.other" not in texts)
        assert not missing, f"{lang}: plural without .other: {missing}"


def used_keys() -> set[str]:
    """The ``ui.*`` and ``area.*`` keys written in the templates and scripts (dynamic keys are not found)."""
    found: set[str] = set()
    for path in (WEB / "templates").glob("*.html"):
        text = path.read_text(encoding="utf-8")
        found.update(first or second for first, second in TEMPLATE_KEY.findall(text))
    for path in (WEB / "static" / "js").rglob("*.js"):
        found.update(USED_KEY.findall(path.read_text(encoding="utf-8")))
    return {key for key in found if "{" not in key}


def test_every_key_used_by_the_pages_exists_in_both_languages():
    keys = used_keys()
    assert "ui.close" in keys and "ui.hotkeys.title" in keys  # the scan really found keys
    for lang in LANGUAGES:
        texts = load(lang)
        plural = {key for key in keys if key not in texts and f"{key}.other" in texts}
        missing = sorted(key for key in keys - plural if key not in texts)
        assert not missing, f"{lang}: used but not defined: {missing}"


def test_no_text_is_defined_that_the_pages_never_use():
    texts = load("en")
    keys = used_keys()
    # keys built at run time: area.<name>, ui.theme.<choice>, ui.language.<code>, ui.toast.<kind>,
    # ui.type.<type>.title|hint|chip, ui.next.<step>.title|text, ui.label.save.<state>,
    # ui.label.source.<source>, ui.reason.<why a project is busy>, ui.learn.level.<level of a suggestion>,
    # ui.activity.kind.<kind of a queue job>, ui.activity.phase.<its phase>,
    # ui.soon.<section without a screen yet>,
    # ui.boxes.done.<kind of change of a box>, ui.boxes.source.<source of a box>,
    # ui.label.via.<how a label was written>, ui.review.segment.<segment of the review>,
    # ui.review.order.<order of a segment>, ui.review.reason.<reason in the most useful order>,
    # ui.models.boxrun.step|state.<step of a detection training>,
    # ui.models.licence.<licence chip of a family>,
    # ui.models.runs.origin.<where a run came from>,
    # ui.evaluate.box.complete.<how much of the reference lists every object>,
    # ui.evaluate.errors.kind|short|side|sort.<kind of error, side of the viewer, order of the images>
    dynamic = (
        "area.",
        "ui.models.group.",  # ui.models.group.<group>.name|when (the groups of ml/catalog/families.py)
        "ui.learn.consent.",  # ui.<learn or example>.consent.title|body|licence|source|where|private
        "ui.example.consent.",
        "ui.class.default_defect",  # read by the server for the first defect class of a new anomaly type
        "ui.models.picker.way_",  # ui.models.picker.way_<all, memory or finetune>
        "ui.theme.",
        "ui.color.name.",  # ui.color.name.<1 to 12>: the name of each palette colour (color-dialog.js)
        "ui.models.boxrun.step.",
        "ui.models.boxrun.state.",
        "ui.models.licence.",
        "ui.models.runs.origin.",
        "ui.evaluate.box.complete.",
        "ui.evaluate.errors.kind.",
        "ui.evaluate.errors.short.",
        "ui.evaluate.errors.side.",
        "ui.evaluate.errors.sort.",
        "ui.language.",
        "ui.toast.",
        "ui.type.",
        "ui.next.",
        "ui.label.save.",
        "ui.label.source.",
        "ui.reason.",
        "ui.learn.level.",
        "ui.activity.kind.",
        "ui.activity.phase.",  # ui.activity.phase.<phase of a queue job> (shell/activity.js)
        "ui.soon.",
        "ui.help.screen.",  # ui.help.screen.<screen>.what|do and ui.help.loop.<step> (shell/help-dialog.js)
        "ui.help.loop.",
        "ui.help.terms.",  # ui.help.terms.<term> (shell/help-dialog.js)
        "ui.models.licence.name.",  # ui.models.licence.name.<id of a licence> (shell/families.js)
        "ui.models.picker.way_",  # ui.models.picker.way_<way>_help (model-picker.js)
        "ui.boxes.done.",
        "ui.boxes.complete.pending.",  # ui.boxes.complete.pending.<shown or hidden>
        "ui.boxes.source.",
        "ui.boxes.flags.",  # ui.boxes.flags.<flag> and mark_<flag> (object-flags.js)
        "ui.boxes.keys.flag_",  # ui.boxes.keys.flag_<flag> (box-shortcuts.js)
        "ui.label.via.",
        "ui.review.segment.",
        "ui.review.order.",
        "ui.review.reason.",
        "ui.review.level_hint.",  # ui.review.level_hint.<all or a level> (review-filter.js)
        "ui.status.",
        "ui.sam.engine.",  # ui.sam.engine.<component> (mask-sam.js)
        "ui.components.name.",  # ui.components.name.<extra>
        "ui.components.env.",  # ui.components.env.<rebuild or delete>.<text>, kind.<kind>, note.<kind>
        "ui.storage.kind.",  # ui.storage.kind.<pip, hub, thumbs or runs>.<text>
        "ui.shapes.",  # ui.shapes.<key of ui.boxes or ui.draw>: words of a segmentation type (shape-words.js)
        "ui.boxbatch.",  # ui.<boxbatch or maskbatch>.<words of the batch dialog> (box-batch.js)
        "ui.maskbatch.",
        "ui.jobs.state.",  # ui.jobs.state.<state of a job> (task-list.js)
        "ui.hotkeys.group.",  # ui.hotkeys.group.<group of a shortcut> (shortcuts-dialog.js)
    )
    unused = sorted(
        key
        for key in texts
        if key.split(".")[0] in {"ui", "area"}
        and key not in keys
        and key.rsplit(".", 1)[0] not in keys
        and not key.startswith(dynamic)
    )
    assert not unused, f"texts nothing uses: {unused}"


def test_pt_says_rotulo_never_the_english_word_label():
    # file names (labels.csv), identifiers and placeholders are not prose
    word = re.compile(r"(?<![\w./{])labels?(?![\w./}])", re.IGNORECASE)
    found = sorted(key for key, text in load("pt").items() if word.search(text))
    assert not found, f"pt texts with the word label (use rótulo): {found}"


def test_en_spells_labeled_the_american_way():
    word = re.compile(r"(?<![{\w])labell", re.IGNORECASE)
    found = sorted(key for key, text in load("en").items() if word.search(text))
    assert not found, f"en texts with labelled/labelling (use labeled/labeling): {found}"


def test_pt_detection_texts_say_caixa_never_box():
    # "bounding box" is the technical term that stays in English; every other pt text says caixa
    word = re.compile(r"(?<!bounding )\bbox(es)?\b", re.IGNORECASE)
    found = sorted(
        key
        for key, text in load("pt").items()
        if "box" in key and word.search(CHOICE_NAME.sub("", PLACEHOLDER.sub("", text)))
    )
    assert not found, f"pt detection texts with the word box (use caixa): {found}"


def test_every_group_of_families_has_a_name_and_a_line_in_both_languages():
    for lang in LANGUAGES:
        texts = load(lang)
        for group in GROUPS:
            assert texts.get(f"ui.models.group.{group}.name") and texts.get(
                f"ui.models.group.{group}.when"
            ), group


def test_every_phase_a_job_can_report_has_a_label_in_both_languages():
    # the phases of the workers (``session.progress(<phase>, ...)``) and the steps of the server
    # (``core/phases.py``); a phase without a label shows only the kind of the job in the Activity panel
    workers = I18N.parent / "ml" / "workers"
    named = set()
    for source in workers.glob("*.py"):
        text = source.read_text(encoding="utf-8")
        named |= set(re.findall(r"\w*PHASE\w*\s*=\s*\"(\w+)\"", text))
        named |= set(re.findall(r"progress\(\s*\"(\w+)\"", text))
    named |= {"download", "measure", "write", "suggest"}
    named -= {"clicks"}  # the interactive click-to-segment worker is not a job of the queue
    for lang in LANGUAGES:
        texts = load(lang)
        missing = sorted(name for name in named if not texts.get(f"ui.activity.phase.{name}"))
        assert not missing, f"{lang}: no Activity label for the phases {missing}"
