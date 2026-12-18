import json

import pytest

from continuous_learning.core.errors_ml import NothingNew
from continuous_learning.ml.learning.nothing_new import head_of, kept_since, refuse_copy, same_version
from continuous_learning.ml.versions.models import CHECK_FILE, version_dir


def card(number, family="cls-memory-dinov2", fingerprint="fp1", head="ridge", candidates=None):
    return {
        "number": number,
        "family": family,
        "support": {"fingerprint": fingerprint},
        "head": {"head": head, "candidates": candidates or {}},
    }


def test_the_asked_head_comes_from_the_run_else_auto_when_heads_were_compared():
    assert head_of(card(1), {1: "knn"}) == "knn"
    assert head_of(card(1, candidates={"ridge": 0.9, "knn": 0.8}), {}) == "auto"
    assert head_of(card(1, head="prototype"), {}) == "prototype"
    assert head_of({"number": 2}, {}) == "auto"


def test_only_the_newest_version_of_the_same_family_and_head_is_compared():
    cards = [card(1, fingerprint="fp1"), card(2, family="cls-memory-siglip2", fingerprint="fp1")]
    assert same_version(cards, {}, "cls-memory-dinov2", "ridge", "fp1") == 1
    assert same_version(cards, {}, "cls-memory-siglip2", "ridge", "fp1") == 2
    assert same_version(cards, {}, "cls-memory-dinov2", "knn", "fp1") is None
    newer = [*cards, card(3, fingerprint="fp2")]
    assert same_version(newer, {}, "cls-memory-dinov2", "ridge", "fp1") is None  # labels changed since m1


def test_a_project_without_versions_is_never_refused(tmp_path):
    refuse_copy(tmp_path, "classification", "cls-memory-dinov2", "auto", "fp1")
    with pytest.raises(NothingNew) as caught:
        raise NothingNew(5)
    assert (caught.value.code, caught.value.params) == ("nothing_new", {"model": 5})


def test_images_kept_to_measure_since_a_version_make_a_new_learning_worth_it(tmp_path):
    folder = version_dir(tmp_path, 1)
    folder.mkdir(parents=True)
    (folder / CHECK_FILE).write_text(json.dumps({"format_version": 1, "ids": ["a", "b"]}), encoding="utf-8")
    assert kept_since(tmp_path, 1, ["a", "b", "c"]) and not kept_since(tmp_path, 1, ["a"])
    assert not kept_since(tmp_path, 2, ["a", "b", "c"])  # a version made before it kept them
