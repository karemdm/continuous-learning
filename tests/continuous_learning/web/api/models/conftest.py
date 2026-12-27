"""Projects the API tests of versions learn from: two classes of coloured images, and boxes of two classes."""

from tests.conftest import answer_of

from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.summaries import ClassImport, ObjectImport
from continuous_learning.projects.image_records import Candidate

BOXES = "/types/detection"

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
