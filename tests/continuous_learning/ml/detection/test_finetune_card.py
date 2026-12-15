from types import SimpleNamespace

from continuous_learning.ml.detection.finetune_card import train_result


def test_the_result_of_a_training_names_the_version_and_keeps_the_levels_of_a_classifier():
    choice = SimpleNamespace(family=SimpleNamespace(id="cls-finetune-timm"), variant={"id": "tiny"})
    result = {"epochs_run": 7, "best_epoch": 5, "validation": {"accuracy": 0.9}}
    card = {"timing": {"seconds": 12.5}}
    done = train_result(
        3, "classification", choice, result, {"n": 1}, {"likely": 4, "uncertain": 2, "x": 9}, card
    )
    assert done["cancelled"] is False and done["model"] == 3
    assert (done["family"], done["variant"], done["seconds"]) == ("cls-finetune-timm", "tiny", 12.5)
    assert (done["epochs_run"], done["best_epoch"]) == (7, 5)
    assert done["levels"] == {"likely": 4, "uncertain": 2, "dont_know": 0}
