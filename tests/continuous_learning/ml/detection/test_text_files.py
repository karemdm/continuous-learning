"""The pinned files of the suggestions by text: the OWLv2 weights and the two tokenizer files."""

import json
from pathlib import Path

import pytest

from continuous_learning.ml.catalog.component_types import ComponentError
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.weights import weights_path
from continuous_learning.ml.detection.text_files import (
    MERGES_ID,
    TEXT_FILE,
    VOCAB_ID,
    default_owl_text,
    read_owl_text,
    text_parts,
)


def test_the_pinned_files_are_the_tokenizer_of_owlv2_at_its_commit():
    pinned = default_owl_text()
    weights = Components().get("owlv2").variant("base").weights
    assert pinned.component == "owlv2"
    assert (pinned.vocab.file, pinned.merges.file) == ("vocab.json", "merges.txt")
    assert pinned.vocab.revision == weights.revision and pinned.vocab.licence == "Apache-2.0"


def test_the_parts_are_the_weights_of_the_default_variant_then_the_two_files(tmp_path):
    parts = text_parts(Components(), default_owl_text(), None, "cpu")
    assert [variant.id for _, variant in parts] == ["base", VOCAB_ID, MERGES_ID]
    names = [weights_path(tmp_path, component, variant).name for component, variant in parts]
    assert names[1].startswith("owlv2-text-vocab-") and names[1].endswith(".json")
    assert names[2].startswith("owlv2-text-merges-") and names[2].endswith(".txt")


def test_every_variant_shares_the_same_tokenizer_files(tmp_path):
    base = text_parts(Components(), default_owl_text(), "base", "cpu")
    large = text_parts(Components(), default_owl_text(), "large", "cpu")
    assert large[0][1].id == "large"
    assert [weights_path(tmp_path, *part) for part in base[1:]] == [
        weights_path(tmp_path, *part) for part in large[1:]
    ]


def test_a_file_that_is_not_pinned_is_refused(tmp_path):
    path = tmp_path / "owl_text.json"
    path.write_text(json.dumps({"component": "owlv2", "files": {"vocab": {"file": "vocab.json"}}}), "utf-8")
    with pytest.raises(ComponentError):
        read_owl_text(path)


def test_a_missing_file_is_refused(tmp_path):
    pinned = json.loads(Path(TEXT_FILE).read_text("utf-8"))
    pinned["files"]["merges"] = None
    path = tmp_path / "owl_text.json"
    path.write_text(json.dumps(pinned), "utf-8")
    with pytest.raises(ValueError):
        read_owl_text(path)
