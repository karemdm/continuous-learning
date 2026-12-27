"""Fixtures and helpers of the learning tests: a project of three classes whose images have embeddings."""

import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.embeddings.embed import choose_extractor
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.learning.learn import submit_learn
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WAIT = 60
FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)
DIM = 48
CLASS_NAMES = ("Rose", "Tulip", "Daisy")


class Stack:
    """A workspace with a project of three classes whose images already have embeddings with structure."""

    def __init__(self, workspace, components, folder, make_image):
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.images.add_removal_listener(self.labels.discard)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()
        self.components = components
        self.devices = DeviceProbe(Path(sys.executable), [])
        self.folder = folder
        self.make_image = make_image
        self.pid = self.projects.create("Flowers").id
        self.class_ids = [self.classes.add(self.pid, name).id for name in CLASS_NAMES]
        self.next_seed = 0

    def add_images(self, count):
        paths = []
        for _ in range(count):
            self.next_seed += 1
            paths.append(
                self.make_image(self.folder / f"{self.next_seed}.jpg", seed=self.next_seed, size=(60, 40))
            )
        before = set(self.images.load(self.pid))
        self.images.ingest(
            self.pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        return [image for image in self.images.load(self.pid) if image not in before]

    @property
    def extractor(self):
        return choose_extractor(self.components.get("fakenet"), None, "cpu")

    def embed_with_structure(self, ids, kinds, noise=0.12, seed=0):
        """Give each image the embedding of its class (``kinds`` holds an index in ``CLASS_NAMES``)."""
        rng = np.random.default_rng(seed)
        centres = np.random.default_rng(99).normal(size=(len(CLASS_NAMES), DIM))
        rows = centres[kinds] + noise * rng.normal(size=(len(ids), DIM))
        rows = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
        EmbeddingStore(self.scheduler.workspace.root, self.extractor.fingerprint).add(ids, rows)

    def populate(self, per_class, teach, references):
        """Make ``per_class`` images per class: ``teach`` get a human label, ``references`` a reference."""
        ids = self.add_images(per_class * len(CLASS_NAMES))
        kinds = np.repeat(np.arange(len(CLASS_NAMES)), per_class)
        self.embed_with_structure(ids, kinds)
        truth = {}
        for number, image_id in enumerate(ids):
            kind, position = int(kinds[number]), number % per_class
            truth[image_id] = self.class_ids[kind]
            if position < teach:
                self.labels.set_class(self.pid, image_id, self.class_ids[kind], 0)
            elif position < teach + references:
                self.labels.import_references(
                    self.pid, [ClassImport(image_id, self.class_ids[kind])], "measure_some"
                )
        return ids, truth

    def learn(self, **options):
        job = submit_learn(
            self.scheduler,
            self.images,
            self.labels,
            self.components,
            self.devices,
            self.pid,
            component_id="fakenet",
            limits=FAST,
            **options,
        )
        return self.scheduler.wait(job.id, WAIT)


@pytest.fixture
def stack(tmp_path, fake_components, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        opened = Stack(workspace, fake_components, tmp_path / "src", make_image)
        yield opened
        opened.scheduler.shutdown()


# the classes of each kind of image: Sky, Tree, both and none of them
KINDS = ((0,), (1,), (0, 1), (2,), ())


@pytest.fixture
def several(tmp_path, fake_components, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        opened = Stack(workspace, fake_components, tmp_path / "src", make_image)
        opened.pid = opened.projects.create("Scenes", multi_label=True).id
        opened.class_ids = [opened.classes.add(opened.pid, name).id for name in ("Sky", "Tree", "Car")]
        yield opened
        opened.scheduler.shutdown()


def populate(stack, per_kind, teach, keep):
    """Give each image the sum of the centres of its classes, label ``teach`` and keep ``keep`` to measure."""
    ids = stack.add_images(per_kind * len(KINDS))
    centres = np.random.default_rng(7).normal(size=(4, DIM))
    rng = np.random.default_rng(1)
    rows, kept = [], []
    for number, image_id in enumerate(ids):
        kind, position = KINDS[number // per_kind], number % per_kind
        rows.append(centres[list(kind) or [3]].sum(axis=0) + 0.1 * rng.normal(size=DIM))
        if position < teach + keep:
            stack.labels.set_classes(stack.pid, image_id, [stack.class_ids[k] for k in kind], 0)
        if teach <= position < teach + keep:
            kept.append(image_id)
    vectors = np.asarray(rows)
    vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
    EmbeddingStore(stack.scheduler.workspace.root, stack.extractor.fingerprint).add(ids, vectors)
    stack.labels.reserve(stack.pid, kept)
    return ids
