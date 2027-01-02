from continuous_learning.cli_api import jobs
from continuous_learning.cli_api.jobs import (
    data_folder_line,
    epoch_text,
    extended_line,
    import_counts,
    imported_nothing,
    job_failed,
    job_text,
    kind_name,
    progress_line,
    read_run,
    refused_file_lines,
    unreadable_line,
    wait_for_job,
)
from continuous_learning.cli_api.transport import ApiError
from continuous_learning.core.config import ENV_LANGUAGE


def job(id, state, result=None, done=0, total=0, error=None, kind="ml_embed", phase=None, unit="images"):
    return {
        "id": id,
        "kind": kind,
        "state": state,
        "progress": {"done": done, "total": total, "unit": unit, "phase": phase},
        "result": result,
        "error_code": error,
    }


class Script:
    def __init__(self, answers):
        self.answers = list(answers)

    def call(self, method, path, body=None):
        return self.answers.pop(0)


def test_a_video_import_says_how_many_nearly_equal_frames_it_left_out():
    result = {"counts": {"added": 6}, "video": {"taken": 6, "skipped": 54}}
    assert import_counts(result) == ["6 added", "54 nearly equal frames skipped"]
    assert import_counts({"counts": {"added": 6}, "video": {"taken": 6, "skipped": 0}}) == ["6 added"]


def test_an_import_names_a_few_of_the_folders_it_could_not_read():
    result = {"counts": {"added": 1, "unreadable": 4}, "unreadable": ["a", "b/c", "d", "e"]}
    assert import_counts(result) == ["1 added", "4 folders not read"]
    assert unreadable_line(result) == ["  not read (no permission or path too long): a, b/c, d, ..."]
    assert unreadable_line({"counts": {"added": 1}}) == []


def test_an_import_names_the_files_it_refused_and_why():
    refused = [
        {"name": "zero.jpg", "code": "empty_file", "params": {}},
        {"name": "text.jpg", "code": "not_an_image", "params": {}},
        {"name": "zero2.jpg", "code": "empty_file", "params": {}},
    ]
    assert refused_file_lines({"refused": refused}) == [
        "  The file is empty (0 bytes): zero.jpg, zero2.jpg",
        "  The file is not an image that can be read, even if its name ends like one: text.jpg",
    ]
    many = [{"name": f"f{n}.jpg", "code": "empty_file", "params": {}} for n in range(3)]
    assert refused_file_lines({"refused": many, "refused_omitted": 4}) == [
        "  The file is empty (0 bytes): f0.jpg, f1.jpg, f2.jpg and 4 more"
    ]
    assert refused_file_lines({"refused": []}) == []


def test_an_import_says_it_left_out_the_data_folder_of_the_app():
    assert data_folder_line({"data_folders": ["cl-data"]}) == [
        "  left out the data folder of the app: cl-data"
    ]
    assert data_folder_line({"data_folders": []}) == []


def test_progress_line_shows_state_phase_and_counts():
    assert progress_line(job("j1", "running", done=2, total=5, phase="embed")) == (
        "Embedding the images: Computing the embeddings, 2 of 5"
    )
    assert (
        progress_line(job("j1", "running", kind="import_images", done=12, total=16))
        == "Importing images: 12 of 16"
    )
    assert progress_line(job("j1", "running", kind="ml_train", done=3, total=40, unit="batches")).endswith(
        ": 3 of 40 batches"
    )
    assert progress_line(job("j1", "queued")) == "Embedding the images: waiting"
    assert progress_line(job("j1", "running", kind="import_images", total=128, phase="labels")) == (
        "Importing images: Adding the labels"
    )
    assert progress_line(job("j1", "running", kind="new_kind")) == "New kind"
    assert progress_line(job("j1", "running", kind="import_images", done=340, phase="listing")) == (
        "Importing images: Looking for images: 340 so far"
    )


def test_a_job_is_followed_until_it_ends_and_its_chain_too(monkeypatch, capsys):
    monkeypatch.setattr(jobs, "POLL_SECONDS", 0)
    api = Script(
        [
            job("j1", "running", done=1, total=2),
            job("j1", "done", {"next_job": "j2"}, done=2, total=2),
            job("j2", "done", kind="learn_and_suggest"),
        ]
    )
    last = wait_for_job(api, {"id": "j1"})
    assert last["id"] == "j2"
    err = capsys.readouterr().err.splitlines()
    # the last end is the final line
    assert err == ["Embedding the images: 1 of 2", "Embedding the images: done"]


def test_a_step_of_a_learning_does_not_write_its_own_end(monkeypatch, capsys):
    monkeypatch.setattr(jobs, "POLL_SECONDS", 0)
    step = {"step_of": "learn_and_suggest"}
    api = Script(
        [
            job("j1", "running", done=2, total=2, phase="embed") | {"params": step},
            job("j1", "done", {"next_job": "j2"}, done=2, total=2) | {"params": step},
            job("j2", "done", kind="learn_and_suggest"),
        ]
    )
    wait_for_job(api, {"id": "j1"})
    err = capsys.readouterr().err.splitlines()
    assert err == ["Learning: Computing the embeddings, 2 of 2"]


def test_a_training_names_its_epoch_and_says_once_when_it_runs_more_epochs_than_asked(monkeypatch, capsys):
    monkeypatch.setattr(jobs, "POLL_SECONDS", 0)
    train = {"kind": "ml_train", "phase": "train", "unit": "batches"}
    running = [job("j1", "running", done=n, total=1860, **train) | {"project": "p1"} for n in (1, 2)]
    for row in running:
        row["params"] = {"type": "detection"}
    run = {"params": {"epochs": 3}, "epochs": 60, "history": []}
    later = run | {"history": [{"epoch": 1}]}
    api = Script([running[0], run, running[1], later, job("j1", "done", kind="ml_train")])
    wait_for_job(api, {"id": "j1"})
    err = capsys.readouterr().err.splitlines()
    assert err[0] == "Learning: epoch 1 of 60, Training, 1 of 1860 batches"
    assert err[1] == "3 epochs asked; a small project runs 60 epochs to train enough"
    assert err[2] == "Learning: epoch 2 of 60, Training, 2 of 1860 batches" and len(err) == 3


def test_the_epoch_is_the_one_being_run_of_the_most_the_training_runs():
    assert epoch_text({"params": {"epochs": 5}, "history": [{}, {}]}) == "epoch 3 of 5"
    assert epoch_text({"epochs": 4, "params": {"epochs": 2}, "history": [{}] * 4}) == "epoch 4 of 4"
    assert epoch_text({"params": {"epochs": 5}, "history": [{}, {}]}, "validate") == "epoch 2 of 5"
    assert epoch_text({"params": {}, "history": []}) == ""
    assert "epoch 2 of 5, Training" in progress_line(
        job("j1", "running", kind="ml_train", phase="train", done=1, total=8), "epoch 2 of 5"
    )


def test_a_training_that_runs_the_epochs_asked_or_cannot_be_read_says_nothing_more():
    running = job("j1", "running", kind="ml_train", phase="train") | {
        "project": "p1",
        "params": {"type": "x"},
    }
    assert extended_line({"params": {"epochs": 1}, "epochs": 1}) == ""

    class Lost:
        def call(self, method, path, body=None):
            raise ApiError(404, "run_not_found", "no run")

    assert read_run(Lost(), running) is None
    assert extended_line({"params": {"epochs": 1}, "epochs": 30}).startswith("1 epoch asked;")


def test_the_end_of_an_onnx_export_names_the_files_the_folder_and_the_check():
    files = {"folder": "/out", "files": ["model.onnx", "model.json"]}
    assert job_text(job("j1", "done", {**files, "check": "passed"}, kind="ml_export_model")) == (
        "Exporting the model: done (job j1): model.onnx, model.json written to /out, checked: same answers as"
        " the model"
    )
    skipped = job_text(job("j2", "done", {**files, "check": "skipped"}, kind="ml_export_model"))
    assert skipped.endswith("written to /out, not checked: ONNX Runtime is not installed")


def test_the_end_of_an_import_or_an_export_is_one_line_with_its_counts(monkeypatch, capsys):
    monkeypatch.setattr(jobs, "POLL_SECONDS", 0)
    again = {
        "counts": {"added": 0, "duplicates": 15, "masks": 15},
        "labels": {"set": 1, "classes_created": ["a"]},
    }
    api = Script(
        [
            job("j1", "running", kind="import_images", done=1, total=2),
            job("j1", "done", again, kind="import_images"),
        ]
    )
    last = wait_for_job(api, {"id": "j1"})
    assert capsys.readouterr().err.splitlines() == ["Importing images: 1 of 2"]  # "done" is not written twice
    assert (
        job_text(last)
        == "Importing images: done (job j1): 1 label on an image already in the project, 15 masks kept with"
        " their images, 1 class made"
    )
    written = {"folder": "/out", "counts": {"images": 126, "boxes": 894, "masks": 0}}
    assert job_text(job("j2", "done", written, kind="export_dataset")) == (
        "Exporting the dataset: done (job j2): 126 images, 894 boxes written to /out"
    )
    restored = {"counts": {"added": 0, "duplicates": 0, "restored": 40}}
    assert job_text(job("j4", "done", restored, kind="import_images")).endswith(": 0 added, 40 restored")
    shapes = {"counts": {"added": 8}, "labels": {"objects": 1, "boxes": 0}}
    assert job_text(job("j3", "done", shapes, kind="import_images")).endswith(": 8 added, 1 shape")
    polygons = {"counts": {"added": 8}, "labels": {"refused": {"box_shape": 29, "box_invalid": 1}}}
    assert job_text(job("j4", "done", polygons, kind="import_images")).splitlines() == [
        "Importing images: done (job j4): 8 added, 30 boxes refused",
        "  29 polygons or other shapes",
        "  1 box that is not four numbers",
    ]
    kinds = {"counts": {"added": 1}, "labels": {"shapes": True, "objects": 0, "refused": {"shape_kind": 1}}}
    assert job_text(job("j5", "done", kinds, kind="import_images")).endswith(
        ": 1 added, 1 shape refused\n  1 box, point or other shape"
    )
    items = [{"image": f"{n}.jpg", "reason": "box_outside"} for n in "abcd"] + [
        {"image": "a.jpg", "reason": "box_outside"}
    ]
    outside = {
        "counts": {"added": 1},
        "labels": {"refused": {"box_outside": 5, "box_degenerate": 1}, "refused_items": items},
    }
    assert job_text(job("j7", "done", outside, kind="import_images")).splitlines()[1:] == [
        "  5 boxes outside the image (a.jpg, b.jpg, c.jpg, ...)",
        "  1 box with no area",
    ]
    csv = {"counts": {"added": 0, "duplicates": 6}, "labels": {"kept": 6, "in_import": 1, "missing_count": 2}}
    assert job_text(job("j6", "done", csv, kind="import_images")).endswith(
        ": 0 added, 6 duplicates, 6 kept their label, 1 listed twice, 2 not found"
    )
    replaced = {"counts": {"added": 0, "duplicates": 5}, "labels": {"replaced": 2, "kept": 1}}
    assert job_text(job("j8", "done", replaced, kind="import_images")).endswith(
        ": 0 added, 5 duplicates, 2 took the imported label, 1 kept its label"
    )


def test_the_end_of_an_import_counts_every_object_and_says_how_many_teach_and_how_many_measure():
    boxes = {
        "counts": {"added": 94},
        "labels": {"set": 20, "reference": 72, "boxes": 21, "reference_boxes": 90},
    }
    assert job_text(job("j1", "done", boxes, kind="import_images")).endswith(
        ": 94 added, 20 labels, 72 kept to measure (not used to teach), "
        "111 boxes (21 teach, 90 kept to measure)"
    )
    shapes = {"counts": {"added": 1}, "labels": {"objects": 3, "reference_objects": 2}}
    assert job_text(job("j2", "done", shapes, kind="import_images")).endswith(
        ": 1 added, 5 shapes (3 teach, 2 kept to measure)"
    )
    only = {"counts": {"added": 1}, "labels": {"objects": 0, "reference_objects": 2}}
    assert job_text(job("j3", "done", only, kind="import_images")).endswith(
        ": 1 added, 2 shapes (0 teach, 2 kept to measure)"
    )


def test_labels_put_on_images_the_project_had_are_not_told_as_duplicates():
    labeled = {"counts": {"added": 0, "duplicates": 40}, "labels": {"set": 40, "boxes": 317}}
    assert job_text(job("j1", "done", labeled, kind="import_images")).endswith(
        ": 40 labels on images already in the project, 317 boxes"
    )
    mixed = {"counts": {"added": 2, "duplicates": 40}, "labels": {"set": 42}}
    assert job_text(job("j2", "done", mixed, kind="import_images")).endswith(
        ": 2 added, 40 duplicates, 42 labels"
    )


def test_an_import_that_found_nothing_is_told_from_one_with_duplicates_or_labels():
    nothing = job(
        "j1", "done", {"counts": {"added": 0, "duplicates": 0}, "labels": {"set": 0}}, kind="import_images"
    )
    again = job("j2", "done", {"counts": {"added": 0, "duplicates": 3}}, kind="import_images")
    only_labels = job("j3", "done", {"counts": {"added": 0}, "labels": {"set": 2}}, kind="import_images")
    queued = job("j4", "queued", kind="import_images")
    other_files = job("j5", "done", {"counts": {"added": 0, "ignored": 1}}, kind="import_images")
    ignored_and_duplicates = job(
        "j6", "done", {"counts": {"duplicates": 2, "ignored": 1}}, kind="import_images"
    )
    items = (nothing, again, only_labels, queued, other_files, ignored_and_duplicates)
    assert [imported_nothing(item) for item in items] == [True, False, False, False, True, False]


def test_the_end_of_a_prediction_says_how_many_images_got_a_suggestion():
    some = job("j4", "done", {"predicted": 3, "suggested": 3}, kind="ml_predict")
    assert job_text(some).endswith("(job j4): 3 images suggested")
    assert job_text(job("j5", "done", {"predicted": 1}, kind="ml_predict")).endswith(": 1 image suggested")
    none = job("j6", "done", {"predicted": 0, "suggested": 0}, kind="ml_predict")
    assert job_text(none).endswith("(job j6): no new image to suggest")


def test_a_measure_says_how_many_images_were_left_out_as_nearly_the_same_as_an_example():
    measure = {"status": "measured", "primary": "macro_f1", "n": 129, "macro_f1": {"value": 1.0}}
    done = job("j1", "done", {"model": 1, "measure": {**measure, "similar_to_example": 1}}, kind="ml_train")
    assert job_text(done).endswith(
        "macro-F1 1.00 on 129 images kept to measure (left out: 1 nearly the same as an example)"
    )
    unread = {**measure, "similar_to_example": 2, "without_embedding": 1}
    assert job_text(job("j3", "done", {"model": 1, "measure": unread}, kind="ml_train")).endswith(
        "(left out: 2 nearly the same as an example, 1 could not be read)"
    )
    none = job("j2", "done", {"model": 1, "measure": {**measure, "similar_to_example": 0}}, kind="ml_train")
    assert job_text(none).endswith("macro-F1 1.00 on 129 images kept to measure")


def test_the_end_of_a_learning_or_a_training_names_its_version_and_measure():
    measured = {"status": "measured", "primary": "macro_f1", "n": 64, "macro_f1": {"value": 0.5245}}
    learned = job("j7", "done", {"model": 3, "measure": measured}, kind="ml_train")
    assert job_text(learned).endswith("(job j7): version m3 made, macro-F1 0.52 on 64 images kept to measure")
    boxes = {
        "status": "measured",
        "primary": "map50",
        "n": {"images": 40, "instances": 300},
        "map50": {"value": 0.5},
    }
    trained = job("j10", "done", {"model": 4, "measure": boxes}, kind="ml_train")
    assert job_text(trained).endswith("(job j10): version m4 made, mAP50 0.50 on 40 images kept to measure")
    multi = {"status": "measured", "primary": "macro_f1", "multi_label": True, "n": 64, "micro_f1": 0.996}
    multi["macro_f1"] = 0.99
    several = job("j11", "done", {"model": 1, "measure": multi}, kind="learn_and_suggest")
    assert job_text(several).endswith(
        "(job j11): version m1 made, micro-F1 1.00 on 64 images kept to measure"
    )
    unmeasured = job(
        "j8", "done", {"model": 2, "measure": {"status": "not_measured"}}, kind="learn_and_suggest"
    )
    assert job_text(unmeasured).endswith("(job j8): version m2 made")
    assert job_text(job("j9", "done", {"cancelled": True}, kind="ml_train")).endswith("(job j9)")


def test_a_failed_job_stops_the_chain_and_counts_as_failed(monkeypatch):
    monkeypatch.setattr(jobs, "POLL_SECONDS", 0)
    api = Script([job("j1", "failed", {"next_job": "j2"}, error="device_unavailable")])
    last = wait_for_job(api, {"id": "j1"})
    assert job_failed(last)
    assert job_text(last).splitlines()[0] == "Embedding the images: failed (job j1)"
    assert "device_unavailable" not in job_text(last)
    assert not job_failed({"state": "done"})
    assert not job_failed(None)


def test_the_error_of_a_job_follows_the_language_of_the_refusals(monkeypatch):
    failed = job("j1", "failed", error="damaged_file")
    monkeypatch.delenv(ENV_LANGUAGE, raising=False)
    assert job_text(failed).splitlines()[1].startswith("A file in the data folder is damaged.")
    monkeypatch.setenv(ENV_LANGUAGE, "pt")
    assert job_text(failed).splitlines()[1].startswith("Um arquivo da pasta de dados está danificado.")


def test_a_component_job_is_named_after_its_component_whatever_its_state():
    running = {
        **job("j1", "running", kind="ml_install_extra", phase="pip_download"),
        "params": {"extra": "sam"},
    }
    assert progress_line(running) == "Installing SAM 2.1: Downloading"
    removed = {**job("j2", "done", kind="ml_uninstall_extra"), "params": {"extra": "custom"}}
    assert progress_line(removed) == "Removing custom: done"
    reading = {**job("j3", "running", kind="ml_embed"), "params": {"step_of": "learn_and_suggest"}}
    assert progress_line(reading) == "Learning"  # a step is named as its action


def test_every_learning_has_one_name_whether_it_learns_by_examples_or_trains():
    by_examples = kind_name("ml_train", {"family": "det-matching-ntt"})
    training = kind_name("ml_train", {"family": "det-deimv2"})
    assert by_examples == training == kind_name("learn_and_suggest") == "Learning"


def test_a_job_about_versions_names_them():
    assert kind_name("ml_apply_model", {"model": 3}) == "Making m3 current"
    assert kind_name("ml_compare", {"a": 1, "b": 2}) == "Comparing m2 with m1"


def test_the_end_of_a_track_import_says_the_boxes_the_frames_and_what_was_left_out():
    result = {
        "video": {"id": "v1", "name": "street.mp4", "frames": 30},
        "frames": {"set": 25, "replaced": 4, "same": 1},
        "boxes": 40,
        "tracks": 2,
        "skipped": 3,
        "failed": 0,
    }
    line = job_text(job("j1", "done", result, kind="import_tracks"))
    assert line.endswith(": 40 boxes on 30 frames of street.mp4, 2 tracks, 3 boxes ignored")
