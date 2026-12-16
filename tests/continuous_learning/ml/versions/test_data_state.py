from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.versions.data_state import data_block, data_changed, labels_fingerprint


def entry(image_id, rev, reference=None, seen=False):
    return LabelEntry(
        image_id, rev, "c001" if rev else None, "human" if rev else None, reference=reference, seen=seen
    )


def test_the_same_labels_give_the_same_fingerprint_and_an_edit_another():
    before = {"a": entry("a", 1), "b": entry("b", 2), "c": None}
    assert labels_fingerprint(before) == labels_fingerprint(dict(reversed(before.items())))
    assert labels_fingerprint(before) != labels_fingerprint({**before, "b": entry("b", 3)})
    assert labels_fingerprint(before) != labels_fingerprint({"a": entry("a", 1), "c": None})  # b removed


def test_an_image_without_a_change_counts_only_when_kept_to_measure():
    plain = {"a": entry("a", 1)}
    assert labels_fingerprint(plain) == labels_fingerprint({**plain, "b": entry("b", 0), "c": None})
    kept = {**plain, "b": entry("b", 0, reference="c002")}
    assert labels_fingerprint(kept) != labels_fingerprint(plain)
    assert labels_fingerprint(
        {**plain, "b": entry("b", 0, reference="c002", seen=True)}
    ) == labels_fingerprint(plain)


def test_excluding_an_image_changes_the_fingerprint():
    entries = {"a": entry("a", 1)}
    assert labels_fingerprint(entries, ["x"]) != labels_fingerprint(entries)
    assert labels_fingerprint(entries, ["x", "x"]) == labels_fingerprint(entries, ["x"])


def test_a_card_says_whether_the_labels_changed():
    entries = {"a": entry("a", 1)}
    card = {"data": data_block(entries)}
    assert data_changed(card, labels_fingerprint(entries)) is False
    assert data_changed(card, labels_fingerprint({"a": entry("a", 2)})) is True
    assert data_changed({}, "x") is None and data_changed({"data": "broken"}, "x") is None
