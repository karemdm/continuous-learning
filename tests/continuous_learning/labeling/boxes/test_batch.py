from continuous_learning.labeling.boxes.batch import error_bound, rank_steps, sample, summarize


def box(number, class_id, level, score):
    return {
        "id": f"s{number}",
        "kind": "box",
        "class": class_id,
        "bbox": [0.1, 0.1, 0.2, 0.2],
        "score": score,
        "level": level,
    }


def pool():
    return [
        ("i1", [box(1, "c1", "uncertain", 0.3), box(2, "c1", "likely", 0.9)]),
        ("i2", [box(1, "c2", "likely", 0.8), box(2, "c2", "likely", 0.7), box(3, "c1", "likely", 0.95)]),
    ]


def test_steps_go_by_rank_of_the_scores_and_start_at_zero():
    scores = [index / 100 for index in range(1, 101)]
    steps = rank_steps(scores)
    assert steps[0] == 0.0 and steps == tuple(sorted(set(steps))) and len(steps) == 21
    gaps = [
        sum(1 for value in scores if low <= value < high)
        for low, high in zip(steps[1:], steps[2:], strict=False)
    ]
    assert max(gaps) - min(gaps) <= 1  # each step hides about the same number of boxes
    assert rank_steps([]) == (0.0,)
    assert rank_steps([0.5, 0.5, 0.5]) == (0.0, 0.5)


def test_the_summary_counts_boxes_and_images_per_level():
    found = summarize(pool())
    assert found.boxes == {"likely": 4, "uncertain": 1}
    assert found.images == {"likely": 2, "uncertain": 1}
    assert found.thresholds[0] == 0.0
    assert summarize([]).boxes == {"likely": 0, "uncertain": 0}


def test_a_sample_is_seeded_and_takes_the_classes_in_turn():
    first = sample(pool(), "likely", 3, 7)
    assert first == sample(pool(), "likely", 3, 7)
    assert len(first) == 3 and {item["class_id"] for item in first} == {"c1", "c2"}
    assert sorted(item["class_id"] for item in first[:2]) == ["c1", "c2"]
    assert len(sample(pool(), "likely", 50, 1)) == 4
    assert sample(pool(), "uncertain", 5, 1)[0]["level"] == "uncertain"
    assert sample([], "likely", 5, 1) == []


def test_the_error_bound_is_the_rule_of_three_or_the_wilson_bound():
    assert error_bound(30, 0) == 10  # 3 / 30
    assert error_bound(30, 1) == 5  # Wilson 95% upper bound is about 17%: 1 in 5.8, down to 5
    assert error_bound(12, 0) == 4
    assert error_bound(8, 0) == 2  # 3 / 8 allows 1 in 2.67: down, never up to 3
    assert error_bound(7, 0) == 2
    assert error_bound(30, 30) == 1
    assert error_bound(1, 0) == 1
    assert error_bound(0, 0) is None
    assert error_bound(30, 1) < error_bound(30, 0)  # one wrong box can only make the bound worse


def test_the_suggested_class_of_a_whole_image_is_sampled_with_the_whole_image():
    whole = {"id": "s1", "kind": "class", "class": "c1", "score": 0.9, "level": "likely"}
    (drawn,) = sample([("i1", [whole])], "likely", 5, 0)
    assert (drawn["bbox"], drawn["kind"], drawn["class_id"]) == ([0.0, 0.0, 1.0, 1.0], "class", "c1")
