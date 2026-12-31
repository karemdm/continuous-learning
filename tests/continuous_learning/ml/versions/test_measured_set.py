import json

from continuous_learning.data.groups import kept_apart, save_groups
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.versions.measured_set import as_measured, read_near
from continuous_learning.ml.versions.models import version_dir, write_card
from continuous_learning.projects.image_records import IMAGES_FILE

A, B, C, D, E = ("a" * 16, "b" * 16, "c" * 16, "d" * 16, "e" * 16)


def reference(image_id):
    return LabelEntry(image_id, 0, None, None, reference="c001")


def test_a_version_reads_the_images_and_groups_it_was_measured_with_not_those_of_now(tmp_path):
    save_groups(tmp_path, "fp1", 0.95, {A: "g1", C: "g1", D: "g2"})
    write_card(tmp_path, 1, {"type": "classification"}, [A], [C, D])
    save_groups(tmp_path, "fp2", 0.95, {A: "g9", D: "g9", E: "g9"})  # a later embedding regroups the images
    entries = {A: LabelEntry(A, 1, "c001", "human"), C: reference(C), D: reference(D), E: reference(E)}
    kept, groups = as_measured(tmp_path, 1, entries, {A: "g9", D: "g9", E: "g9"})
    assert set(kept) == {A, C, D}  # E was reserved after the version learned
    assert groups == {A: "g1", C: "g1", D: "g2"}
    assert read_near(tmp_path, 1) == groups


def test_a_version_that_kept_nothing_is_read_with_the_images_and_groups_of_now(tmp_path):
    write_card(tmp_path, 1, {"type": "classification"})
    entries = {C: reference(C)}
    assert as_measured(tmp_path, 1, entries, {C: "g1"}) == (entries, {C: "g1"})
    write_card(tmp_path, 2, {"type": "classification"}, [A], [C])
    (version_dir(tmp_path, 2) / "near.json").write_text("{not json", encoding="utf-8")
    assert read_near(tmp_path, 2) is None


def test_a_frame_whose_video_holds_an_example_is_left_out_of_the_measure_of_an_older_version(tmp_path):
    save_groups(tmp_path, "fp1", 0.95, {A: "g1", C: "g2", D: "g3"})
    write_card(tmp_path, 1, {"type": "classification"}, [A], [C, D])  # kept before the frames had a video
    entry = {"name": "x.jpg", "ext": ".jpg", "bytes": 1, "w": 1, "h": 1, "added": "", "group": "video:v"}
    images = {A: entry, C: entry}
    (tmp_path / IMAGES_FILE).write_text(json.dumps({"format_version": 1, "images": images}), encoding="utf-8")
    entries = {A: LabelEntry(A, 1, "c001", "human"), C: reference(C), D: reference(D)}
    kept, groups = as_measured(tmp_path, 1, entries, {})
    assert groups == {A: "video:v", C: "video:v", D: "g3"}
    assert kept_apart(kept, [A], groups) == ({A: entries[A], D: entries[D]}, 1)
