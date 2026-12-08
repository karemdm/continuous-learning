import pytest

from continuous_learning.ml.learning.rounds import round_stats


def test_each_round_counts_what_was_accepted_and_what_was_corrected():
    origins = [("confirmed", {"model": 1})] * 3 + [("corrected", {"model": 1})]
    origins += [("confirmed", {"model": 3})] * 2 + [("corrected", {"model": 3})] * 2
    rounds = round_stats(origins)
    assert [item["model"] for item in rounds] == [1, 3]
    assert (rounds[0]["accepted"], rounds[0]["corrected"], rounds[0]["reviewed"]) == (3, 1, 4)
    assert rounds[0]["fraction"] == pytest.approx(0.75) and rounds[0]["strategy"] == "explore"
    assert rounds[1]["fraction"] == pytest.approx(0.5) and rounds[1]["strategy"] == "refine"


def test_other_sources_and_origins_without_a_model_are_left_out():
    assert (
        round_stats([("accepted_batch", {"model": 1}), ("confirmed", {}), ("corrected", {"model": None})])
        == []
    )
    assert round_stats([]) == []
