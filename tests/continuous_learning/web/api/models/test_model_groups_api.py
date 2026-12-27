"""Tests of model_groups_api."""

from tests.conftest import answer_of

from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.summaries import ClassImport, ObjectImport
from continuous_learning.ml.anomaly.compare_anomaly import write_reference_scores
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.detection.measured_boxes import write_measured_boxes
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.ml.versions.versions import write_answers
from continuous_learning.projects.image_records import Candidate

TYPE = "/types/classification"
BOXES = "/types/detection"
FOLDERS = ("C:/photos/day", "C:/photos/night")


def classification_project(client, tmp_path, colour_image):
    """Two classes, ten images of each in two import folders, all kept to measure; night images are tagged."""
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
    classes = [state.classes.add(pid, name).id for name in ("Red", "Blue")]
    for batch, folder in enumerate(FOLDERS):
        paths = [
            colour_image(tmp_path / str(batch) / f"{kind}-{n}.png", kind, batch * 1000 + kind * 100 + n)
            for kind in (0, 1)
            for n in range(10)
        ]
        state.images.ingest(
            pid,
            [Candidate(path, f"{batch}-{path.name}", folder) for path in paths],
            lambda *_: None,
            lambda: False,
        )
    truth, night = {}, []
    for image_id, found in state.images.load(pid).items():
        batch, kind, _ = found.name.removesuffix(".png").split("-")
        state.labels.import_references(pid, [ClassImport(image_id, classes[int(kind)])], "measure_some")
        truth[image_id] = (classes[int(kind)], classes[1 - int(kind)], batch == "1")
        if batch == "1":
            night.append(image_id)
    state.tags.add(pid, night, "Night")
    return pid, truth


def version(client, pid, answers, annotation_type="classification", card=None, scored=None):
    project_dir = client.app.state.projects.path_of(pid)
    number = reserve_number(project_dir)
    write_card(project_dir, number, {"type": annotation_type, **(card or {})})
    if answers is not None:
        write_answers(project_dir, number, answers)
    if annotation_type == "detection" and answers is not None:
        write_measured_boxes(
            project_dir, number, answers if scored is None else scored
        )  # what Measure scored
    return number


def test_a_classifier_is_measured_by_tag_and_by_import_batch(client, tmp_path, colour_image):
    pid, truth = classification_project(client, tmp_path, colour_image)
    answers = {}
    for n, (image_id, (right, other, is_night)) in enumerate(sorted(truth.items())):
        answers[image_id] = {"class": other if is_night and n % 2 else right}
    number = version(client, pid, answers)
    base = f"/api/projects/{pid}{TYPE}/models/{number}/groups"
    by_tag = client.get(base, params={"by": "tag"}).json()
    assert by_tag["metric"] == "macro_f1" and by_tag["unit"] == "images" and by_tag["measured"] == 40
    assert by_tag["floor"] == 10 and "sizes" not in by_tag
    night, untagged = by_tag["groups"]
    assert night["group"] == "Night" and night["n"] == 20 and night["status"] == "measured"
    assert untagged["group"] is None and untagged["n"] == 20 and untagged["macro_f1"]["value"] == 1.0
    assert night["much_worse"] and not untagged["much_worse"]
    wrong = sorted(image_id for image_id, answer in answers.items() if answer["class"] != truth[image_id][0])
    assert night["rest"]["value"] == 1.0 and night["error_ids"] == wrong and night["errors"] == len(wrong)
    by_batch = client.get(base, params={"by": "batch"}).json()
    assert [row["group"] for row in by_batch["groups"]] == ["day", "night"]  # the folder, never the path
    assert [row["much_worse"] for row in by_batch["groups"]] == [False, True]


def test_refusals(client, tmp_path, colour_image):
    pid, truth = classification_project(client, tmp_path, colour_image)
    base = f"/api/projects/{pid}{TYPE}/models"
    without = version(client, pid, None)
    refused = client.get(f"{base}/{without}/groups", params={"by": "tag"})
    assert refused.status_code == 409 and refused.json()["code"] == "groups_not_available"
    answered = version(client, pid, {image_id: {"class": item[0]} for image_id, item in truth.items()})
    by_size = client.get(f"{base}/{answered}/groups", params={"by": "size"})
    assert by_size.status_code == 409 and by_size.json()["params"]["reason"] == "size"
    assert client.get(f"{base}/{answered}/groups", params={"by": "colour"}).status_code == 422
    missing = client.get(f"{base}/9/groups", params={"by": "tag"})
    assert missing.status_code == 404 and missing.json()["code"] == "model_not_found"


def test_no_image_kept_to_measure_gives_no_group(client):
    pid = client.post("/api/projects", json={"name": "Empty"}).json()["id"]
    number = version(client, pid, {})
    result = client.get(f"/api/projects/{pid}{TYPE}/models/{number}/groups", params={"by": "tag"}).json()
    assert result["measured"] == 0 and result["groups"] == []


def test_boxes_are_measured_by_object_size_with_the_cut_offs_written(client, tmp_path, make_image):
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Boxes", "types": ["detection"]}).json()["id"]
    scratch = state.classes.add(pid, "Scratch", annotation_type="detection").id
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(12)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    small, large = [0.1, 0.1, 0.04, 0.04], [0.4, 0.4, 0.5, 0.5]
    for image_id in state.images.load(pid):
        inputs = [BoxInput(None, scratch, small), BoxInput(None, scratch, large)]
        answer_of(
            state.labels.import_box_reference_batch(
                pid, [ObjectImport(image_id, tuple(inputs), True)], "measure_all"
            )
        )
    answers = {
        image_id: {"boxes": [{"class": scratch, "bbox": large, "score": 0.9}]}
        for image_id in state.images.load(pid)
    }
    number = version(client, pid, answers, "detection", {"classes": [scratch]})
    result = client.get(f"/api/projects/{pid}{BOXES}/models/{number}/groups", params={"by": "size"}).json()
    assert result["metric"] == "map50" and result["unit"] == "objects" and result["measured"] == 12
    assert result["sizes"]["names"] == ["small", "medium", "large"]
    assert 0 < result["sizes"]["small_below"] < result["sizes"]["large_from"] < 1
    small_row, medium_row, large_row = result["groups"]
    assert small_row["n"] == 12 and small_row["map50"]["value"] == 0.0 and small_row["much_worse"]
    assert small_row["errors"] == 12 and sorted(small_row["error_ids"]) == sorted(state.images.load(pid))
    assert medium_row["n"] == 0 and medium_row["status"] == "none"
    assert large_row["map50"]["value"] == 1.0
    by_tag = client.get(f"/api/projects/{pid}{BOXES}/models/{number}/groups", params={"by": "tag"}).json()
    assert [(row["group"], row["n"]) for row in by_tag["groups"]] == [(None, 24)]  # no image has a tag


def test_boxes_are_split_from_the_boxes_measure_scored_not_from_the_suggestions(client, tmp_path, make_image):
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Boxes", "types": ["detection"]}).json()["id"]
    scratch = state.classes.add(pid, "Scratch", annotation_type="detection").id
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(12)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    box = [0.4, 0.4, 0.5, 0.5]
    for image_id in state.images.load(pid):
        answer_of(
            state.labels.import_box_reference_batch(
                pid, [ObjectImport(image_id, (BoxInput(None, scratch, box),), True)], "measure_all"
            )
        )
    ids = state.images.load(pid)
    below = {image_id: {"boxes": [{"class": scratch, "bbox": box, "score": 0.02}]} for image_id in ids}
    card = {"classes": [scratch]}
    number = version(client, pid, {image_id: {"boxes": []} for image_id in ids}, "detection", card, below)
    result = client.get(f"/api/projects/{pid}{BOXES}/models/{number}/groups", params={"by": "batch"}).json()
    assert [(row["n"], row["map50"]["value"]) for row in result["groups"]] == [(12, 1.0)]  # as Measure
    older = version(client, pid, None, "detection", card)
    refused = client.get(f"/api/projects/{pid}{BOXES}/models/{older}/groups", params={"by": "batch"})
    assert refused.status_code == 409 and refused.json()["params"]["reason"] == "measure_not_kept"


def test_a_version_of_regions_has_no_groups_yet(client):
    pid = client.post("/api/projects", json={"name": "Seg", "types": ["segmentation"]}).json()["id"]
    number = version(client, pid, {}, "segmentation", {"output": "region_probs"})
    refused = client.get(
        f"/api/projects/{pid}/types/segmentation/models/{number}/groups", params={"by": "tag"}
    )
    assert refused.status_code == 409 and refused.json()["params"]["reason"] == "output"


def anomaly_project(client, tmp_path, colour_image):
    """48 images kept to measure, normal and defect in turn; the second half is tagged Glare."""
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Parts"}).json()["id"]
    state.projects.add_type(pid, "anomaly")
    normal = normal_class(state.projects.get(pid))
    defect = next(item.id for item in state.projects.get(pid).classes_of("anomaly") if not item.reserved)
    paths = [colour_image(tmp_path / "src" / f"{n}.png", n % 2, n) for n in range(48)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    ids = sorted(state.images.load(pid))
    for index, image_id in enumerate(ids):
        state.labels.import_references(
            pid,
            [ClassImport(image_id, defect if index % 2 else normal)],
            "measure_some",
            annotation_type="anomaly",
        )
    glare = ids[24:]
    state.tags.add(pid, glare, "Glare")
    return pid, ids, glare


def anomaly_version(client, pid, ids, glare, backwards_on_glare):
    """A version whose scores rank every image right, or backwards on the images with glare."""
    number = version(client, pid, None, "anomaly", {"levels": {"threshold": 0.5}})
    wrong = set(glare) if backwards_on_glare else set()
    scores = {i: (0.8 if (n % 2) != (i in wrong) else 0.2) + n / 1000 for n, i in enumerate(ids)}
    write_reference_scores(client.app.state.projects.path_of(pid), number, scores)
    return number


def test_anomaly_is_measured_by_tag_on_the_image_auroc_and_has_no_object_size(client, tmp_path, colour_image):
    pid, ids, glare = anomaly_project(client, tmp_path, colour_image)
    number = anomaly_version(client, pid, ids, glare, backwards_on_glare=True)
    base = f"/api/projects/{pid}/types/anomaly/models/{number}/groups"
    result = client.get(base, params={"by": "tag"}).json()
    assert result["metric"] == "auroc" and result["unit"] == "images" and result["measured"] == 48
    assert result["floor"] == 10
    tagged, untagged = result["groups"]
    assert tagged["group"] == "Glare" and tagged["much_worse"] and tagged["auroc"]["value"] == 0.0
    assert tagged["errors"] == 24 and sorted(tagged["error_ids"]) == glare
    assert untagged["group"] is None and untagged["auroc"]["value"] == 1.0 and not untagged["much_worse"]
    by_batch = client.get(base, params={"by": "batch"}).json()
    assert [row["group"] for row in by_batch["groups"]] == ["src"]
    by_size = client.get(base, params={"by": "size"})
    assert by_size.status_code == 409 and by_size.json()["params"]["reason"] == "size"


def test_two_anomaly_versions_are_compared_by_tag_on_the_image_auroc(client, tmp_path, colour_image):
    pid, ids, glare = anomaly_project(client, tmp_path, colour_image)
    first = anomaly_version(client, pid, ids, glare, backwards_on_glare=True)
    second = anomaly_version(client, pid, ids, glare, backwards_on_glare=False)
    base = f"/api/projects/{pid}/types/anomaly/models/compare/groups"
    result = client.get(base, params={"a": first, "b": second, "by": "tag"}).json()
    assert result["metric"] == "auroc" and result["unit"] == "images" and result["measured"] == 48
    tagged, untagged = result["groups"]
    assert tagged["group"] == "Glare" and tagged["change"] == "better"
    assert tagged["a"]["value"] == 0.0 and tagged["b"]["value"] == 1.0
    assert untagged["group"] is None and untagged["change"] == "no_clear_difference"


def test_two_classifiers_are_compared_by_group_on_the_images_both_answered(client, tmp_path, colour_image):
    pid, truth = classification_project(client, tmp_path, colour_image)
    flipped = {}
    for n, (image_id, (right, other, is_night)) in enumerate(sorted(truth.items())):
        flipped[image_id] = {"class": other if is_night and n % 2 else right}
    first = version(client, pid, flipped)
    second = version(client, pid, {image_id: {"class": item[0]} for image_id, item in truth.items()})
    base = f"/api/projects/{pid}{TYPE}/models/compare/groups"
    result = client.get(base, params={"a": first, "b": second, "by": "tag"}).json()
    assert result["a"] == first and result["b"] == second and result["metric"] == "macro_f1"
    assert result["measured"] == 40 and result["floor"] == 10 and "sizes" not in result
    night, untagged = result["groups"]
    assert night["group"] == "Night" and night["change"] == "better" and night["b"]["value"] == 1.0
    assert untagged["group"] is None and untagged["change"] == "no_clear_difference"
    back = client.get(base, params={"a": second, "b": first, "by": "batch"}).json()
    assert [(row["group"], row["change"]) for row in back["groups"]] == [
        ("day", "no_clear_difference"),
        ("night", "worse"),
    ]
    by_size = client.get(base, params={"a": first, "b": second, "by": "size"})
    assert by_size.status_code == 409 and by_size.json()["params"]["reason"] == "size"
    missing = client.get(base, params={"a": first, "b": 9, "by": "tag"})
    assert missing.status_code == 404 and missing.json()["code"] == "model_not_found"
    assert client.get(base, params={"a": first, "by": "tag"}).status_code == 422
    for a, b in ((first, first), (0, second)):  # a version against itself, a number below 1
        refused = client.get(base, params={"a": a, "b": b, "by": "tag"})
        assert refused.status_code == 422 and refused.json()["code"] == "invalid_request"
    alone = client.get(f"/api/projects/{pid}{TYPE}/models/{first}/groups", params={"by": "tag"})
    assert alone.status_code == 200  # the route of one version is still reached


def test_boxes_are_compared_by_object_size_on_the_images_both_answered(client, tmp_path, make_image):
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Boxes", "types": ["detection"]}).json()["id"]
    scratch = state.classes.add(pid, "Scratch", annotation_type="detection").id
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(12)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    small, large = [0.1, 0.1, 0.04, 0.04], [0.4, 0.4, 0.5, 0.5]
    for image_id in state.images.load(pid):
        inputs = [BoxInput(None, scratch, small), BoxInput(None, scratch, large)]
        answer_of(
            state.labels.import_box_reference_batch(
                pid, [ObjectImport(image_id, tuple(inputs), True)], "measure_all"
            )
        )
    ids = sorted(state.images.load(pid))
    found = [{"class": scratch, "bbox": large, "score": 0.9}]
    card = {"classes": [scratch]}
    first = version(client, pid, {image_id: {"boxes": found} for image_id in ids}, "detection", card)
    both = [*found, {"class": scratch, "bbox": small, "score": 0.9}]
    second = version(client, pid, {image_id: {"boxes": both} for image_id in ids[1:]}, "detection", card)
    params = {"a": first, "b": second, "by": "size"}
    result = client.get(f"/api/projects/{pid}{BOXES}/models/compare/groups", params=params).json()
    assert result["metric"] == "map50" and result["unit"] == "objects" and result["measured"] == 11
    assert result["sizes"]["names"] == ["small", "medium", "large"]
    small_row, medium_row, large_row = result["groups"]
    assert small_row["n"] == 11 and small_row["change"] == "better"
    assert small_row["a"]["value"] == 0.0 and small_row["b"]["value"] == 1.0
    assert medium_row["status"] == "none" and large_row["change"] == "no_clear_difference"


def test_regions_cannot_be_compared_by_group(client):
    pid = client.post("/api/projects", json={"name": "Seg", "types": ["segmentation"]}).json()["id"]
    pair = [version(client, pid, {}, "segmentation", {"output": "region_probs"}) for _ in range(2)]
    refused = client.get(
        f"/api/projects/{pid}/types/segmentation/models/compare/groups",
        params={"a": pair[0], "b": pair[1], "by": "tag"},
    )
    assert refused.status_code == 409 and refused.json()["params"]["reason"] == "output"
