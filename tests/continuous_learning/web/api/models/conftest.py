"""Projects the API tests of versions learn from (classes, boxes, masks, import folders) and training."""

from tests.conftest import answer_of
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.summaries import ClassImport, ObjectImport
from continuous_learning.labeling.shapes.shapes import POLYGON, ShapeInput
from continuous_learning.projects.image_records import Candidate

BOXES = "/types/detection"
MASKS = "/types/segmentation"
FOLDERS = ("C:/photos/day", "C:/photos/night")
TRIANGLE = ((0.1, 0.1), (0.5, 0.1), (0.3, 0.5))

SHAPES = ([0.1, 0.1, 0.3, 0.3], [0.55, 0.5, 0.35, 0.4])


def project(client, tmp_path, fake_families, fake_components, make_colour):
    """Two classes of coloured images: 6 taught and 10 reference images each, 2 left alone."""
    state = client.app.state
    state.families, state.components = fake_families, fake_components
    pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
    classes = [state.classes.add(pid, name).id for name in ("Red", "Blue")]
    paths = [
        make_colour(tmp_path / "src" / f"{kind}-{n}.png", kind, kind * 100 + n)
        for kind in (0, 1)
        for n in range(18)
    ]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    names = {record.name: image_id for image_id, record in state.images.load(pid).items()}
    for path in paths:
        kind, number = (int(part) for part in path.stem.split("-"))
        image_id = names[path.name]
        if number < 6:
            state.labels.set_class(pid, image_id, classes[kind], 0)
        elif number < 16:
            state.labels.import_references(pid, [ClassImport(image_id, classes[kind])], "measure_some")
    return pid


def boxes_project(client, tmp_path, make_image):
    """A detection project: 8 images with a box of each class (complete), 12 with reference boxes, 2 alone."""
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Boxes", "types": ["detection"]}).json()["id"]
    classes = [state.classes.add(pid, name, annotation_type="detection").id for name in ("Scratch", "Dent")]
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(22)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    names = {record.name: image_id for image_id, record in state.images.load(pid).items()}
    ids = [names[f"{n}.jpg"] for n in range(22)]
    boxes = [{"class_id": class_id, "bbox": bbox} for class_id, bbox in zip(classes, SHAPES, strict=True)]
    for image_id in ids[:8]:
        body = {"rev": 0, "boxes": boxes, "complete": True}
        assert client.put(f"/api/projects/{pid}{BOXES}/labels/{image_id}/boxes", json=body).status_code == 200
    for image_id in ids[8:20]:
        inputs = [BoxInput(None, item["class_id"], item["bbox"]) for item in boxes]
        answer_of(
            state.labels.import_box_reference_batch(
                pid, [ObjectImport(image_id, tuple(inputs), True)], "measure_all"
            )
        )
    return pid, ids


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


def masks_with_reference(client, tmp_path, make_image, apart=False):
    """A segmentation project: 12 images with a polygon of each class (complete), 12 kept to measure."""
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Masks", "types": ["segmentation"]}).json()["id"]
    classes = [
        state.classes.add(pid, name, annotation_type="segmentation").id for name in ("Scratch", "Dent")
    ]
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(25)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    names = {record.name: image_id for image_id, record in state.images.load(pid).items()}
    ids = [names[f"{n}.jpg"] for n in range(25)]
    lower = tuple((x, y + 0.4) for x, y in TRIANGLE)  # a class that does not hide the other one
    shapes = [
        ShapeInput(None, class_id, POLYGON, points=lower if apart and n else TRIANGLE)
        for n, class_id in enumerate(classes)
    ]
    for image_id in ids[:12]:
        state.labels.set_shapes(pid, image_id, shapes, 0, annotation_type="segmentation", complete=True)
    for image_id in ids[12:24]:
        answer_of(
            state.labels.import_shape_reference_batch(
                pid,
                [ObjectImport(image_id, tuple(shapes), True)],
                "measure_all",
                annotation_type="segmentation",
            )
        )
    return pid, ids


def train(client, pid, **body):
    """Learn a classification version with ``body`` and give the finished job."""
    response = client.post(f"/api/projects/{pid}/types/classification/train", json={"device": "cpu", **body})
    assert response.status_code == 202, response.json()
    return wait_for_job(client, response.json()["id"])


def train_masks(client, pid, family):
    """Learn a segmentation version of ``family`` and check that its job is done."""
    response = client.post(f"/api/projects/{pid}{MASKS}/train", json={"family": family, "device": "cpu"})
    assert response.status_code == 202, response.json()
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
