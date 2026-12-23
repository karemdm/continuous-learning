"""A number in front of a noun has the singular too: plural keys (``.one``/``.other``) or an inline choice.

``{n} images`` reads "1 images" for one item; the text writes ``{n} {n:image|images}`` instead, or splits into
``key.one`` and ``key.other``.
"""

import json
import re
from pathlib import Path

I18N = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "i18n"
NOUNS = {
    "en": (
        r"(?:new |more |common |reference )?(?:images|boxes|examples|masks|regions|objects|groups|answers"
        r"|characters|shapes|suggestions|vertices|subfolders|folders|levels|days|degrees|patches|draws|megapixels)"
    ),
    "pt": (
        r"(?:novos |novas )?(?:imagens|caixas|exemplos|máscaras|regiões|objetos|grupos|respostas|caracteres"
        r"|formas|sugestões|vértices|subpastas|pastas|níveis|dias|graus|sorteios)"
    ),
}
# placeholders that hold a name, never a count
NAMES = {"name", "family", "model", "component", "type", "method", "source", "target", "listing", "level"}
# in a key with plural forms the form is chosen by the count, shown as ``count`` or formatted as ``shown``
# or ``number``
PLURAL_FORMS = {"zero", "one", "other"}
CHOSEN = {"count", "shown", "number"}
CHOICE = re.compile(r"\{(\w+):(?:[^{}|]|\{\w+\})*\|(?:[^{}|]|\{\w+\})*\}")


def load(lang: str) -> dict[str, str]:
    return json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))


def counters(texts: dict[str, str], key: str) -> set[str]:
    """The placeholders a key with plural forms writes in its ``.one`` form before a singular noun."""
    one = texts.get(key.rsplit(".", 1)[0] + ".one", "")
    return set(re.findall(r"\{(\w+)\} [a-zà-ú]", one)) - set(re.findall(r"\{(\w+)\} \{", one))


def bare_counts(lang: str) -> list[str]:
    """The keys of a language whose text puts a count in front of a plural noun with no singular form."""
    pattern = re.compile(r"\{(\w+)\} " + NOUNS[lang] + r"\b")
    texts = load(lang)
    found = []
    for key, text in texts.items():
        allowed = NAMES | CHOSEN | counters(texts, key) if key.rsplit(".", 1)[-1] in PLURAL_FORMS else NAMES
        if any(name not in allowed for name in pattern.findall(CHOICE.sub("", text))):
            found.append(key)
    return found


def test_en_counts_have_a_singular_form():
    assert bare_counts("en") == []


def test_pt_counts_have_a_singular_form():
    assert bare_counts("pt") == []


def test_one_count_in_en_reads_singular():
    assert not re.search(r"\b1 (images|boxes|examples)\b", " ".join(load("en").values()))


def test_the_size_of_a_job_in_the_plan_reads_singular_for_one_image():
    # the form follows the number of jobs, so the size has its own choice
    texts = load("en")
    assert all("{size:image|images}" in texts[f"ui.tasks.plan.jobs.{form}"] for form in ("one", "other"))
