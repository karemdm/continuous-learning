"""Tests of measure.primary."""

from continuous_learning.ml.measure.primary import primary_of_card, with_primary


def test_every_type_names_its_main_metric():
    cards = [
        {"type": "classification"},
        {"type": "detection"},
        {"type": "segmentation", "output": "instance_masks"},
        {"type": "segmentation", "measure": {"output": "region_probs"}},
        {"type": "anomaly"},
    ]
    assert [primary_of_card(card) for card in cards] == ["macro_f1", "map50", "map50", "miou", "auroc"]


def test_an_old_measure_gets_its_primary_and_a_new_one_is_left_as_it_is():
    old = {"type": "detection", "measure": {"status": "measured", "n": {"images": 3, "instances": 5}}}
    new = {"type": "detection", "measure": {"status": "measured", "primary": "map50"}}
    assert with_primary(old)["measure"]["primary"] == "map50" and "primary" not in old["measure"]
    assert with_primary(new) is new and with_primary({"type": "anomaly"}) == {"type": "anomaly"}
