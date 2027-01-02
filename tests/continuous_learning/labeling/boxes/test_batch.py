from continuous_learning.labeling.boxes.batch import (
    error_bound,
    level_runs,
    rank_steps,
    sample,
    step_below,
    summarize,
    unchecked_bound,
)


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
    scores = [(index + 0.5) / 100 for index in range(100)]
    steps = rank_steps(scores)
    assert steps[0] == 0.0 and steps == tuple(sorted(set(steps))) and len(steps) == 21
    gaps = [
        sum(1 for value in scores if low <= value < high)
        for low, high in zip(steps[1:], steps[2:], strict=False)
    ]
    assert max(gaps) - min(gaps) <= 1  # each step hides about the same number of boxes
    assert rank_steps([]) == (0.0,)
    assert rank_steps([0.5, 0.5, 0.5]) == (0.0, 0.5)


def test_a_step_is_the_hundredth_below_its_box_so_the_box_stays_shown_at_it():
    scores = [0.87626, 0.88585, 0.29, 0.58, 0.5, 0.009, 1.0]
    assert [step_below(score) for score in scores] == [0.87, 0.88, 0.29, 0.58, 0.5, 0.0, 1.0]
    assert all(step_below(score) <= score for score in [index / 1000 for index in range(1001)])
    steps = rank_steps([0.87626, 0.88585, 0.90304, 0.99957])
    assert steps == (0.0, 0.87, 0.88, 0.9, 0.99)


def test_the_summary_counts_boxes_and_images_per_level():
    found = summarize(pool())
    assert found.boxes == {"likely": 4, "uncertain": 1}
    assert found.images == {"likely": 2, "uncertain": 1}
    assert found.thresholds[0] == 0.0
    assert summarize([]).boxes == {"likely": 0, "uncertain": 0}
    assert found.from_text == 0


def test_the_summary_counts_the_boxes_found_from_a_text():
    text = {**box(3, "c1", "uncertain", 0.2), "prompt": {"text": "a dent"}}
    assert summarize([("i1", [box(1, "c1", "uncertain", 0.3), text])]).from_text == 1


def dominated(frequent, rare, others=1):
    """A pool of Likely boxes where class c0 has ``frequent`` boxes and each other class ``rare``."""
    boxes = [box(number, "c0", "likely", 0.9) for number in range(frequent)]
    for other in range(1, others + 1):
        boxes += [box(f"{other}-{number}", f"c{other}", "likely", 0.9) for number in range(rare)]
    return [("i1", boxes)]


def test_a_sample_is_seeded_and_drawn_from_one_level():
    first = sample(pool(), "likely", 3, 7)
    assert first == sample(pool(), "likely", 3, 7)
    assert len(first) == 3 and all(item["level"] == "likely" for item in first)
    assert len(sample(pool(), "likely", 50, 1)) == 4
    assert sample(pool(), "uncertain", 5, 1)[0]["level"] == "uncertain"
    assert sample([], "likely", 5, 1) == []


def test_a_dominant_class_fills_the_sample_in_its_share_of_the_batch():
    batch = dominated(900, 20, others=5)  # c0 is 90% of the batch
    drawn = [sample(batch, "likely", 30, seed) for seed in range(200)]
    shares = [sum(item["class_id"] == "c0" for item in items) / 30 for items in drawn]
    assert 0.87 < sum(shares) / len(shares) < 0.93  # not 5 of 30, as taking the six classes in turn gave


def test_the_bound_holds_for_the_batch_when_one_class_dominates():
    batch = dominated(1000, 15)
    wrong_ids = {f"s{number}" for number in range(300)}  # 30% of c0 wrong, c1 all right: 29.6% of the batch
    true_share = len(wrong_ids) / 1015
    missed = 0
    for seed in range(400):
        drawn = sample(batch, "likely", 30, seed)
        k = error_bound(30, sum(item["id"] in wrong_ids for item in drawn))
        missed += 1 / k < true_share
    assert missed / 400 <= 0.05  # a one-sided 95% bound is below the truth at most 1 time in 20


def test_the_error_bound_is_the_exact_one_sided_95_bound():
    assert error_bound(30, 0) == 10  # 1 - 0.05 ** (1 / 30) = 9.5%, about the rule of three
    assert error_bound(30, 1) == 6  # Clopper-Pearson upper bound 14.9%: 1 in 6.7, down to 6
    assert error_bound(30, 2) == 5
    assert error_bound(12, 0) == 4
    assert error_bound(8, 0) == 3  # 31.2% allows 1 in 3.2: down, never up to 4
    assert error_bound(7, 0) == 2
    assert error_bound(300, 0) == 100
    assert error_bound(30, 30) == 1
    assert error_bound(1, 0) == 1
    assert error_bound(0, 0) is None
    assert error_bound(30, 1) < error_bound(30, 0)  # one wrong box can only make the bound worse


def test_the_suggested_class_of_a_whole_image_is_sampled_with_the_whole_image():
    whole = {"id": "s1", "kind": "class", "class": "c1", "score": 0.9, "level": "likely"}
    (drawn,) = sample([("i1", [whole])], "likely", 5, 0)
    assert (drawn["bbox"], drawn["kind"], drawn["class_id"]) == ([0.0, 0.0, 1.0, 1.0], "class", "c1")


def test_the_sample_names_the_run_of_each_suggestion_and_the_runs_of_the_level():
    first = [{**box(1, "c1", "likely", 0.9), "run": "j2"}, {**box(2, "c1", "uncertain", 0.4), "run": "j3"}]
    made = [("i1", first)]
    made.append(("i2", [box(1, "c1", "likely", 0.8), {**box(2, "c1", "likely", 0.7), "run": "j1"}]))
    assert sorted(str(item["run"]) for item in sample(made, "likely", 5, 0)) == ["None", "j1", "j2"]
    assert (level_runs(made, "likely"), level_runs(made, "uncertain"), level_runs([], "likely")) == (
        ["j1", "j2"],
        ["j3"],
        [],
    )


def test_the_bound_of_the_unchecked_rest_counts_the_size_of_the_batch():
    assert unchecked_bound(8, 8, 0) == (0, 0)  # the sample is the whole batch: nothing accepted unchecked
    assert unchecked_bound(10, 12, 1) == (0, 0)
    assert unchecked_bound(40, 14, 0) == (26, 6)  # tighter than 1 in 5 of a batch without end
    assert unchecked_bound(12, 11, 0) == (1, 1)  # never "none" while one is unchecked
    unchecked, most = unchecked_bound(100_000, 30, 0)
    assert unchecked == 99_970 and unchecked // most == error_bound(30, 0)  # a large batch: as without end
    assert unchecked_bound(40, 14, 2)[1] > unchecked_bound(40, 14, 0)[1]
