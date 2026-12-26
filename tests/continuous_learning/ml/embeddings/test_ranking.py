import numpy as np
import pytest

from continuous_learning.labeling.classes.review import DONT_KNOW, LIKELY, UNCERTAIN
from continuous_learning.ml.embeddings.ranking import (
    AT_RANDOM,
    EXPLORE,
    LOOKS_NEW,
    REFINE,
    UNSURE,
    VARIETY,
    draws_of,
    most_useful_order,
    nearest_distance,
    next_drawn,
    pool_of,
    reason_of,
    spread_order,
    strategy_of,
    uncertainty_ranking,
)


def clusters(per_cluster=20, count=5, dim=8, seed=0):
    """Unit vectors in ``count`` tight clusters; row ``i`` belongs to cluster ``i // per_cluster``."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((count, dim))
    vectors = np.repeat(centres, per_cluster, axis=0) + 0.05 * rng.standard_normal((count * per_cluster, dim))
    vectors = vectors.astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_the_nearest_distance_is_one_minus_the_best_cosine_and_two_without_centres():
    vectors = np.eye(3, dtype=np.float32)
    assert np.allclose(nearest_distance(vectors, vectors[:1], chunk=2), [0.0, 1.0, 1.0])
    assert np.allclose(nearest_distance(vectors, np.zeros((0, 3), np.float32)), [2.0, 2.0, 2.0])


def test_the_cold_start_covers_every_cluster_first_and_gives_every_row_once():
    vectors = clusters()
    order = spread_order(vectors, np.zeros((0, 8), np.float32), limit=10)
    assert sorted(order.tolist()) == list(range(100))
    assert {int(row) // 20 for row in order[:5]} == set(range(5))
    assert spread_order(np.zeros((0, 8), np.float32), np.zeros((0, 8), np.float32)).size == 0


def test_the_cold_start_starts_far_from_the_labelled_images():
    vectors = clusters()
    order = spread_order(vectors[20:], vectors[:20], limit=4)
    assert {int(row) // 20 for row in order[:4]} == {0, 1, 2, 3}  # clusters 1 to 4 (cluster 0 is labelled)


def test_dont_know_comes_first_then_the_lowest_margin():
    ranking = uncertainty_ranking(np.array([0.5, 0.1, 0.9, 0.1]), [UNCERTAIN, UNCERTAIN, DONT_KNOW, LIKELY])
    assert ranking.tolist() == [2, 1, 3, 0]


def test_the_reason_is_a_word_by_level():
    assert reason_of(DONT_KNOW) == LOOKS_NEW
    assert reason_of(UNCERTAIN) == UNSURE
    assert reason_of(LIKELY) is None


def test_a_block_spreads_over_clusters_instead_of_taking_the_lowest_margins_of_one():
    vectors = clusters()
    margins = np.linspace(0.0, 1.0, 100)  # cluster 0 has the 20 lowest margins
    levels = [UNCERTAIN] * 100
    order = most_useful_order(vectors, np.zeros((0, 8), np.float32), margins, levels, block=5, pool=60)
    assert {int(row) // 20 for row in order.rows[:5]} == {0, 1, 2}  # the pool holds clusters 0 to 2
    assert sorted(order.rows.tolist()) == list(range(100))
    assert order.reasons[:5] == [UNSURE] * 5


def test_a_near_duplicate_group_gives_one_image_per_block():
    vectors = clusters(per_cluster=2, count=4)
    groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
    margins = np.zeros(8)
    order = most_useful_order(
        vectors, vectors[:0], margins, [UNCERTAIN] * 8, groups, block=4, pool=8, limit=8
    )
    assert sorted(groups[row] for row in order.rows[:4]) == ["a", "b", "c", "d"]
    assert sorted(order.rows.tolist()) == list(range(8))


def test_a_block_takes_a_second_image_of_a_group_when_nothing_else_is_left():
    vectors = clusters(per_cluster=3, count=1)
    order = most_useful_order(vectors, vectors[:0], np.zeros(3), [UNCERTAIN] * 3, ["g"] * 3, block=3)
    assert sorted(order.rows.tolist()) == [0, 1, 2]


def test_after_the_spread_part_the_ranking_alone_decides_and_likely_has_no_reason():
    vectors = clusters()
    margins = np.linspace(1.0, 0.0, 100)
    levels = [LIKELY] * 50 + [UNCERTAIN] * 49 + [DONT_KNOW]
    order = most_useful_order(vectors, vectors[:0], margins, levels, block=2, pool=4, limit=4)
    assert order.rows[0] == 99 and order.reasons[0] == LOOKS_NEW
    assert order.rows[4:].tolist() == [row for row in range(98, -1, -1) if row not in order.rows[:4]]
    assert order.reasons[-1] is None
    likely_picked = most_useful_order(vectors, vectors[:0], np.zeros(100), [LIKELY] * 100, limit=3)
    assert likely_picked.reasons[:3] == [VARIETY] * 3 and likely_picked.reasons[3] is None


def test_the_order_is_deterministic_and_the_cold_start_has_variety_reasons():
    vectors = clusters(seed=4)
    first = most_useful_order(vectors, vectors[:3])
    assert first.rows.tolist() == most_useful_order(vectors, vectors[:3]).rows.tolist()
    assert set(first.reasons) == {VARIETY}


def test_lengths_must_match():
    vectors = clusters(per_cluster=2, count=2)
    with pytest.raises(ValueError, match="group"):
        most_useful_order(vectors, vectors[:0], groups=["a"])
    with pytest.raises(ValueError, match="margin"):
        most_useful_order(vectors, vectors[:0], np.zeros(4))
    with pytest.raises(ValueError, match="margin"):
        most_useful_order(vectors, vectors[:0], np.zeros(3), [UNCERTAIN] * 4)
    with pytest.raises(ValueError, match="draw"):
        most_useful_order(vectors, vectors[:0], np.zeros(4), [UNCERTAIN] * 4, draws=np.zeros(3))


def test_a_pool_smaller_than_a_block_still_orders_every_image():
    vectors = clusters(per_cluster=3, count=2)
    order = most_useful_order(vectors, vectors[:0], np.arange(6.0), [UNCERTAIN] * 6, block=5, pool=2)
    assert sorted(order.rows.tolist()) == list(range(6))
    assert order.rows[:2].tolist() in ([0, 1], [1, 0])


def test_the_strategy_explores_in_the_first_two_rounds_and_refines_from_the_third():
    assert [strategy_of(number) for number in (1, 2, 3, 7)] == [EXPLORE, EXPLORE, REFINE, REFINE]
    assert [pool_of(number) for number in (1, 2, 3)] == [30, 30, 10]


def test_golden_order_of_the_rounds():
    vectors = clusters()
    margins = np.linspace(0.0, 1.0, len(vectors)).astype(np.float32)
    levels = [UNCERTAIN] * len(vectors)
    empty = np.zeros((0, 8), np.float32)
    second = most_useful_order(vectors, empty, margins, levels, pool=pool_of(2))
    third = most_useful_order(vectors, empty, margins, levels, pool=pool_of(3))
    assert second.rows[:10].tolist() == [0, 24, 8, 1, 12, 14, 28, 2, 11, 3]  # spread over the wide pool
    assert third.rows[:10].tolist() == [0, 8, 1, 2, 7, 3, 9, 4, 5, 6]  # the ten most uncertain
    assert sorted(third.rows[:10].tolist()) == list(range(10))


def test_the_draws_are_fixed_by_the_id_alone_and_below_one():
    ids = [f"{number:016x}" for number in range(200)]
    draws = draws_of(ids)
    assert draws.shape == (200,) and ((draws >= 0) & (draws < 1)).all()
    assert draws_of(ids[::-1]).tolist() == draws[::-1].tolist()  # the same image, the same draw
    assert draws_of(ids[:3]).tolist() == draws[:3].tolist()  # whatever the other images are
    assert len(set(draws.tolist())) == 200
    assert 0.3 < float(draws.mean()) < 0.7  # spread over [0, 1), not tied to the id order
    assert draws_of([]).shape == (0,)


def test_the_next_drawn_image_skips_the_ones_taken():
    taken = np.array([True, False, True, False])
    drawn = np.array([2, 0, 3, 1])
    assert next_drawn(drawn, taken, 0) == 2
    assert next_drawn(drawn, taken, 3) == 3
    assert next_drawn(drawn, np.ones(4, dtype=bool), 0) == 4


def test_the_last_images_of_each_block_are_drawn_at_random_in_the_order_of_the_draws():
    vectors = clusters()
    margins = np.linspace(0.0, 1.0, 100)  # the lowest margins are the first rows
    levels = [UNCERTAIN] * 50 + [LIKELY] * 50
    draws = np.linspace(1.0, 0.0, 100, endpoint=False)  # the last rows are drawn first
    plain = most_useful_order(vectors, vectors[:0], margins, levels, pool=10)
    mixed = most_useful_order(vectors, vectors[:0], margins, levels, pool=10, draws=draws)
    useful = 10 - AT_RANDOM
    assert mixed.rows[:useful].tolist() == plain.rows[:useful].tolist()  # the same useful images first
    assert mixed.rows[useful:10].tolist() == [99, 98]  # then the first draws, wherever they rank
    assert mixed.reasons[:useful] == [UNSURE] * useful and mixed.reasons[useful:10] == [VARIETY] * 2
    assert mixed.rows[18:20].tolist() == [97, 96]  # the next block draws the next ones
    assert sorted(mixed.rows.tolist()) == list(range(100))


def test_a_drawn_image_already_taken_is_skipped_and_a_block_keeps_one_useful_image():
    vectors = clusters(per_cluster=3, count=2)
    margins = np.arange(6.0)
    draws = np.array([0.0, 0.1, 0.9, 0.8, 0.7, 0.6])  # the two most useful images are also drawn first
    order = most_useful_order(vectors, vectors[:0], margins, [UNCERTAIN] * 6, block=4, pool=2, draws=draws)
    assert order.rows[:4].tolist() in ([0, 1, 5, 4], [1, 0, 5, 4])
    tiny = most_useful_order(vectors, vectors[:0], margins, [UNCERTAIN] * 6, block=1, pool=1, draws=draws)
    assert tiny.rows.tolist() == list(range(6))  # a block of one stays useful: nothing is drawn
    assert most_useful_order(vectors, vectors[:0], draws=draws).reasons == [VARIETY] * 6  # cold start
