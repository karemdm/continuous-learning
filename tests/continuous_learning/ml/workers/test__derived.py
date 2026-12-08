import numpy as np
import pytest

from continuous_learning.ml.workers import _derived as derived


def mask(*rows):
    return np.array([[cell == "#" for cell in row] for row in rows])


def test_components_are_four_connected_and_numbered_by_their_first_cell():
    labels, count = derived.label_components(mask("#..#", "#..#", "..#."))
    assert count == 3
    assert labels[0, 0] == labels[1, 0] == 1 and labels[0, 3] == labels[1, 3] == 2 and labels[2, 2] == 3


def test_an_empty_mask_has_no_component():
    labels, count = derived.label_components(np.zeros((3, 3), dtype=bool))
    assert count == 0 and not labels.any()


def test_opening_drops_a_speck_and_keeps_a_block():
    blobs = mask("#####..#", "#####...", "#####...")
    cleaned = derived.clean(blobs, "open")
    assert not cleaned[0, 7] and cleaned[1, 2] and cleaned[:, :5].all()


def test_closing_fills_a_gap_inside_a_blob():
    blobs = mask("#####", "##.##", "#####")
    assert derived.clean(blobs, "close")[1, 2]
    assert not derived.clean(blobs, "none")[1, 2]


def test_open_close_does_both():
    blobs = mask("#####..#", "##.##...", "#####...")
    cleaned = derived.clean(blobs, "open_close")
    assert cleaned[1, 2] and not cleaned[0, 7]


def test_the_box_of_a_blob_is_relative_and_its_score_the_mean_probability():
    plane = np.zeros((4, 8), dtype=np.float32)
    plane[1:3, 2:6] = [[0.6, 0.8, 0.8, 0.6], [0.6, 0.8, 0.8, 0.6]]
    assert derived.plane_boxes(plane, 0.5, 0.0, "none") == [([0.25, 0.25, 0.5, 0.5], 0.7)]


def test_a_blob_under_the_minimum_area_is_left_out():
    plane = np.zeros((10, 10), dtype=np.float32)
    plane[0, 0] = 0.9
    plane[4:8, 4:8] = 0.9
    boxes = derived.plane_boxes(plane, 0.5, 0.05, "none")
    assert [box for box, _ in boxes] == [[0.4, 0.4, 0.4, 0.4]]
    assert len(derived.plane_boxes(plane, 0.5, 0.0, "none")) == 2


def test_cells_below_the_threshold_make_no_box():
    assert derived.plane_boxes(np.full((4, 4), 0.4, dtype=np.float32), 0.5, 0.0, "none") == []


def test_an_anomaly_map_is_put_on_the_scale_of_its_version_with_the_threshold_at_half():
    values = np.array([0.1, 0.3, 0.5, 0.9, 2.0], dtype=np.float32)
    plane = derived.anomaly_plane(values, 0.1, 0.5)
    assert plane.tolist() == pytest.approx([0.0, 0.25, 0.5, 1.0, 1.0])
    assert plane.dtype == np.float32


def test_a_threshold_not_above_the_median_splits_the_map_at_the_median():
    values = np.array([0.1, 0.2, 0.9], dtype=np.float32)
    assert derived.anomaly_plane(values, 0.2, 0.2).tolist() == [0.0, 0.0, 1.0]


def test_a_blob_under_the_share_of_the_largest_is_left_out():
    plane = np.zeros((6, 6), dtype=np.float32)
    plane[:3, :3] = 0.9  # 9 cells
    plane[5, 5] = 0.9  # 1 cell
    assert len(derived.plane_boxes(plane, 0.5, 0.0, "none")) == 2
    assert len(derived.plane_boxes(plane, 0.5, 0.0, "none", relative=0.1)) == 2  # 1 is exactly a tenth
    assert len(derived.plane_boxes(plane, 0.5, 0.0, "none", relative=0.2)) == 1
    assert derived.plane_boxes(np.zeros((4, 4), dtype=np.float32), 0.5, 0.0, "none", relative=0.5) == []
