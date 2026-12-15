"""One word per concept in pt and en (docs/UX.md, Words): words the texts stopped using stay out."""

import json
import re
from pathlib import Path

I18N = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "i18n"

# the old word, with the one that replaced it in the message
NOT_IN_PT = {
    r"\bexclu\w*": "apagar",
    r"\b[Tt]ir(ar|a|ou)\b": "remover (or apagar when the data is destroyed)",
    r"\btreinos?\b": "treinamento",
    r"\b[Mm]odelo m\{": "versão m{n}",
    r"\bv\{version\}": "m{version}",
    r"\bpredi[çc]\w*|\bPrevendo\b": "sugestão",
    r"\bworkspace\b": "pasta de dados",
    r"\bbounding box": "caixas",
    r"aprende (com|por) exemplos": "aprende pelos exemplos",
    r"\bAs originais\b|\bOs originais no app não são": "Os originais no app não mudam",
    # terms kept in English in pt (docs/UX.md, Words)
    r"\blotes?\b": "batch",
    r"\bgrades?\b": "grid",
    r"\bagrupamentos?\b": "cluster, or say grupos",
    r"\bquadros?\b": "frame",
    r"\bépocas?\b": "epoch",
    r"\betiquetas?\b": "tag",
    # one name for a run, as the tab says
    r"\bruns?\b(?!-)": "execução",
}
NOT_IN_EN = {
    r"\b[Mm]odel m\{": "version m{n}",
    r"\bv\{version\}": "m{version}",
    r"\b(left|leave) the evaluation": "left the measure",
    r"\bprediction is running|\bPredicting the images": "suggestions",
}


def load(lang: str) -> dict[str, str]:
    return json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))


def test_the_texts_do_not_use_the_second_name_of_a_concept():
    for lang, banned in (("pt", NOT_IN_PT), ("en", NOT_IN_EN)):
        for key, text in load(lang).items():
            for pattern, instead in banned.items():
                assert not re.search(pattern, text), f"{lang} {key} says {pattern!r}; write {instead}: {text}"


def test_the_two_export_dialogs_make_the_same_promise_about_the_originals():
    pt = load("pt")
    keys = [key for key in pt if key.startswith("ui.export.intro")]
    assert len(keys) >= 6
    assert all("Os originais no app não mudam" in pt[key] for key in keys)


def test_deleting_all_boxes_or_shapes_says_delete_and_trash_says_trash():
    # Delete destroys data; Remove keeps it elsewhere; the selection bar sends images to the trash
    en, pt = load("en"), load("pt")
    for kind in ("boxes", "shapes"):
        assert en[f"ui.{kind}.delete_all"].startswith("Delete all")
        assert pt[f"ui.{kind}.delete_all"].startswith("Apagar todas")
    assert "trash" in en["ui.data.selection.remove.other"]
    assert "lixeira" in pt["ui.data.selection.remove.other"]


# en spells as in American English, as "labeled" and "dataset" already do; placeholders are code names
BRITISH = re.compile(r"\b(colours?|cancell\w*|licences?|recognis\w*|labell\w*)\b", re.IGNORECASE)


def test_en_uses_american_spelling():
    found = {
        key: BRITISH.findall(text)
        for key, text in load("en").items()
        if BRITISH.search(re.sub(r"\{[^{}]*\}", "", text))
    }
    assert not found, f"British spelling in en (write color, canceled, license, recognize, labeled): {found}"
