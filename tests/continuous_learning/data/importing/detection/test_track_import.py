import json

import pytest
from tests.continuous_learning.data.importing.detection.conftest import DETECTION, VIDEO, WAIT, write_mot

from continuous_learning.core.errors_data import (
    BoxFormatUnknown,
    FileNotFound,
    TrackVideoAmbiguous,
    TrackVideoFrames,
    TrackVideoNotFound,
)
from continuous_learning.core.storage import write_json
from continuous_learning.data.export.dataset_export import submit_export
from continuous_learning.data.export.plan import ExportOptions
from continuous_learning.data.formats.track_files import CVAT_VIDEO, MOT
from continuous_learning.data.importing.classification.labeled_names import EXISTING, NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.track_import import (
    apply_tracks,
    prepare_tracks,
    preview_json,
    preview_tracks,
    read_track_file,
)


def export_video(stack, project_id, folder, format_name):
    """Export the frames of the clip in a track format."""
    _, images, labels, _, scheduler = stack
    options = ExportOptions(annotation_type=DETECTION, format=format_name, video=VIDEO)
    job = scheduler.wait(submit_export(scheduler, images, labels, project_id, folder, options).id, WAIT)
    assert job.state == "done", job.error


def import_tracks(images, labels, classes, project_id, path, choices):
    """Prepare then apply an import of a track file at once."""
    return apply_tracks(labels, prepare_tracks(images, classes, project_id, path, choices))


def tracks_of(labels, project_id, frames):
    """The class, track and held mark of the boxes of each frame."""
    found = []
    for image_id in frames:
        objects = labels.get(project_id, image_id, annotation_type=DETECTION).objects
        found.append([(item["class"], item.get("track"), bool(item.get("interpolated"))) for item in objects])
    return found


@pytest.mark.parametrize("format_name", [MOT, CVAT_VIDEO])
def test_a_round_trip_keeps_the_tracks_and_the_held_boxes(stack, tmp_path, clip, format_name):
    _, images, labels, classes, _ = stack
    project_id, frames = clip
    before = tracks_of(labels, project_id, frames)
    export_video(stack, project_id, tmp_path / "out", format_name)
    for image_id in frames:
        rev = labels.get(project_id, image_id, annotation_type=DETECTION).rev
        labels.set_boxes(project_id, image_id, [], rev)
    choices = [ClassChoice("car", EXISTING, "c001")]
    result = import_tracks(images, labels, classes, project_id, str(tmp_path / "out"), choices)
    assert result["video"] == {"id": VIDEO, "name": "clip.mp4", "frames": 4}  # as in the preview
    assert result["held"] == 1 and result["boxes"] == 4 and result["failed"] == 0
    after = tracks_of(labels, project_id, frames)
    assert [[(name, held) for name, _, held in boxes] for boxes in after] == [
        [(name, held) for name, _, held in boxes] for boxes in before
    ]
    assert after[0][0][1] == after[1][0][1] == after[2][0][1] is not None  # one track over three frames
    assert after[3][0][1] is None  # a box with no track comes back with none
    assert all(labels.get(project_id, image_id, annotation_type=DETECTION).complete for image_id in frames)


def test_the_apply_tells_the_frames_done_and_stops_when_cancelled(stack, tmp_path, clip, monkeypatch):
    _, images, labels, classes, _ = stack
    project_id, frames = clip
    monkeypatch.setattr("continuous_learning.data.importing.detection.track_import.BULK_CHUNK", 2)
    plan = prepare_tracks(images, classes, project_id, str(write_mot(tmp_path / "seq")), [])
    assert [item.image_id for item in plan.wanted] == []  # no choice: every name is ignored
    choices = [ClassChoice("car", EXISTING, "c001"), ClassChoice("bus", EXISTING, "c001")]
    plan = prepare_tracks(images, classes, project_id, str(write_mot(tmp_path / "seq")), choices)
    told = []
    stopped = apply_tracks(labels, plan, lambda done, total: told.append((done, total)), lambda: bool(told))
    assert (told, stopped["cancelled"], sum(stopped["frames"].values())) == ([(2, 3)], True, 2)
    done = apply_tracks(labels, plan)
    assert done["cancelled"] is False and done["frames"] == {"set": 0, "replaced": 1, "same": 2}


def test_the_preview_finds_the_video_and_writes_nothing(stack, tmp_path, clip):
    _, images, labels, _, _ = stack
    project_id, frames = clip
    preview = preview_tracks(images, labels, project_id, str(write_mot(tmp_path / "seq")))
    out = preview_json(preview)
    assert out["video"] == {"id": VIDEO, "name": "clip.mp4", "frames": 4}
    assert (out["format"], out["tracks"], out["boxes"], out["held"], out["replaced"]) == (MOT, 1, 3, 1, 3)
    assert [(item["name"], item["boxes"]) for item in out["names"]] == [("car", 2), ("bus", 1)]
    assert out["names"][0]["suggestion"]["class_id"] == "c001"
    assert labels.get(project_id, frames[0], annotation_type=DETECTION).objects[0]["bbox"][0] == 0.1


def test_the_import_creates_classes_ignores_names_and_counts_the_geometry_refused(stack, tmp_path, clip):
    _, images, labels, classes, _ = stack
    project_id, frames = clip
    lines = ["1,5,0,0,24,12,1,1,1", "1,6,200,200,10,10,1,1,1", "3,-1,48,24,24,12,1,2,1", "4,7,0,0,9,9,1,3,1"]
    source = write_mot(tmp_path / "seq", lines=lines, labels="car\nbus\nvan\n")
    choices = [ClassChoice("car", EXISTING, "c001"), ClassChoice("bus", NEW, None)]
    result = import_tracks(images, labels, classes, project_id, str(source / "gt" / "gt.txt"), choices)
    assert result["classes_created"] == ["bus"] and result["skipped"] == 1  # van has no choice
    assert result["refused"] == {"box_outside": 1}
    assert result["frames"] == {"set": 0, "replaced": 2, "same": 0}
    assert labels.get(project_id, frames[0], annotation_type=DETECTION).objects[0]["track"] == 5
    assert labels.get(project_id, frames[1], annotation_type=DETECTION).objects  # no box in the file: kept


def test_a_file_of_another_video_or_length_is_refused_before_any_class_is_made(stack, tmp_path, clip):
    _, images, labels, classes, _ = stack
    project_id, _ = clip
    choices = [ClassChoice("bus", NEW, None)]
    with pytest.raises(TrackVideoNotFound):
        import_tracks(images, labels, classes, project_id, str(write_mot(tmp_path / "a", "other")), choices)
    with pytest.raises(TrackVideoFrames):
        import_tracks(images, labels, classes, project_id, str(write_mot(tmp_path / "b", frames=5)), choices)
    assert [item.name for item in stack[0].get(project_id).classes_of(DETECTION)] == ["car"]


def test_two_videos_of_the_same_name_and_length_are_ambiguous(stack, tmp_path, clip):
    projects, images, labels, _, _ = stack
    project_id, frames = clip
    other = "ef" * 8
    path = projects.path_of(project_id)
    write_json(path / "videos" / f"{other}.json", {"format_version": 1, "id": other, "name": "CLIP.avi"})
    data = (path / "images.json").read_text(encoding="utf-8")
    write_json(path / "images.json", _moved(data, frames[2:], other))
    with pytest.raises(TrackVideoFrames):  # each has two frames now
        preview_tracks(images, labels, project_id, str(write_mot(tmp_path / "a")))
    with pytest.raises(TrackVideoAmbiguous):
        preview_tracks(images, labels, project_id, str(write_mot(tmp_path / "b", frames=2)))


def _moved(text, image_ids, video):
    """The ``images.json`` with some frames moved to another video."""
    data = json.loads(text)
    for image_id in image_ids:
        data["images"][image_id]["video"] = video
    return data


def test_read_track_file_tells_the_format_from_the_path(tmp_path):
    sequence = write_mot(tmp_path / "seq")
    for path in (sequence, sequence / "gt", sequence / "gt" / "gt.txt", sequence / "seqinfo.ini"):
        assert read_track_file(str(path)).format == MOT
    other = tmp_path / "boxes.json"
    other.write_text("{}", encoding="utf-8")
    with pytest.raises(BoxFormatUnknown):
        read_track_file(str(other))
    with pytest.raises(FileNotFound):
        read_track_file(str(tmp_path / "missing.xml"))
