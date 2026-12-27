"""Tests of segmentation.state."""

import sys
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import answer_of

from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.detection import choice as detect_choice
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.segmentation import measure as segment_measure
from continuous_learning.ml.segmentation import predict as segment_predict
from continuous_learning.ml.segmentation import segment
from continuous_learning.ml.segmentation import state as segment_state
from continuous_learning.ml.segmentation.mask_predictions import INSTANCES_FOLDER, REGIONS_FOLDER
from continuous_learning.ml.segmentation.region_baseline import position_prior, write_prior
from continuous_learning.ml.versions.versions import read_order
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WAIT = 60

FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)

TRIANGLE = [[0.5, 0.5], [0.9, 0.5], [0.7, 0.9]]

SEGMENTATION = "segmentation"


class SegmentKit:
    """A project of polygons and masks, the scheduler and the in-tree catalogue (the fakes run for real)."""

    def __init__(self, workspace, folder: Path, make_image) -> None:
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()
        self.devices = DeviceProbe(Path(sys.executable), ["numpy"])
        self.families = Families()
        self.folder = folder
        self.make_image = make_image
        self.pid = self.projects.create("Parts", types=["classification", SEGMENTATION]).id
        self.class_ids = [
            self.classes.add(self.pid, name, annotation_type=SEGMENTATION).id for name in ("Scratch", "Dent")
        ]
        self.seed = 0

    @property
    def project_dir(self) -> Path:
        return self.projects.path_of(self.pid)

    def add_images(self, count: int) -> list[str]:
        paths = []
        for _ in range(count):
            self.seed += 1
            paths.append(self.make_image(self.folder / f"{self.seed}.jpg", seed=self.seed, size=(80, 60)))
        self.images.ingest(
            self.pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        by_name = {record.name: image_id for image_id, record in self.images.load(self.pid).items()}
        return [by_name[path.name] for path in paths]

    def shapes(self) -> list[ShapeInput]:
        pixels = np.zeros((60, 80), dtype=bool)
        pixels[6:24, 8:32] = True
        return [
            ShapeInput(None, self.class_ids[0], MASK, mask=pixels),
            ShapeInput(None, self.class_ids[1], POLYGON, points=tuple(map(tuple, TRIANGLE))),
        ]

    def add_reference(self, count: int) -> list[str]:
        ids = self.add_images(count)
        for image_id in ids:
            answer_of(
                self.labels.import_shape_reference_batch(
                    self.pid,
                    [ObjectImport(image_id, tuple(self.shapes()), True)],
                    "measure_all",
                    annotation_type=SEGMENTATION,
                )
            )
        return ids

    def populate(self, teach: int, unlabelled: int) -> dict[str, list[str]]:
        taught = self.add_images(teach)
        for image_id in taught:
            self.labels.set_shapes(
                self.pid, image_id, self.shapes(), 0, annotation_type=SEGMENTATION, complete=True
            )
        return {"taught": taught, "unlabelled": self.add_images(unlabelled)}

    def train(self, **options):
        return segment.submit_train(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.pid,
            family_id=options.pop("family_id", "fake-instance"),
            device="cpu",
            limits=FAST,
            **options,
        )

    def predict(self, **options):
        return segment_predict.submit_predict(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.pid,
            device="cpu",
            limits=FAST,
            **options,
        )


@pytest.fixture
def kit(tmp_path, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        made = SegmentKit(workspace, tmp_path / "src", make_image)
        yield made
        made.scheduler.shutdown()


def test_the_family_output_and_the_segmenters_are_told_from_the_manifest():
    families = Families()
    assert segment_state.output_of(families.get("fake-instance")) == "instance_masks"
    assert segment_state.output_of(families.get("fake-semantic")) == "region_probs"
    assert segment_state.output_of(families.get("fake-detect")) is None
    assert segment.is_segmenter(families.get("fake-instance")) and segment.is_segmenter(
        families.get("fake-semantic")
    )
    assert not segment.is_segmenter(families.get("fake-detect"))
    assert not segment.is_segmenter(families.get("int-sam21"))


def test_guesses_of_a_region_file_are_a_region_per_class_with_the_mean_probability(tmp_path):
    probs = np.zeros((2, 4, 4), dtype=np.float16)
    probs[0, :, :2] = 0.9
    probs[1, 2:, 2:] = 0.7
    folder = tmp_path / REGIONS_FOLDER
    folder.mkdir()
    np.savez(folder / "a.npz", classes=np.array(["c1", "c2"]), probs=probs)
    reading = segment_state.Reading(
        "region_probs", REGIONS_FOLDER, ["c1", "c2", "c3"], 0.3, 0.5, 0.5, {"c2": 0.8}, True
    )
    found = segment_state.guesses_of(folder / "a.npz", reading, (8, 8), 0.8)
    assert [(item.class_id, round(item.score, 2), item.level) for item in found] == [("c1", 0.9, "likely")]
    softer = segment_state.Reading(
        "region_probs", REGIONS_FOLDER, ["c1", "c2", "c3"], 0.3, 0.5, 0.5, {}, False
    )
    both = segment_state.guesses_of(folder / "a.npz", softer, (8, 8), 0.0)
    assert [(item.class_id, item.level) for item in both] == [("c1", "uncertain"), ("c2", "uncertain")]
    assert isinstance(both[0], MaskGuess) and both[0].mask.shape == (8, 8)


def test_split_guesses_of_a_region_are_one_per_part_with_the_probability_under_each(tmp_path):
    probs = np.zeros((1, 4, 8), dtype=np.float16)
    probs[0, :, :2] = 0.9
    probs[0, :, 5:] = 0.6
    folder = tmp_path / REGIONS_FOLDER
    folder.mkdir()
    np.savez(folder / "a.npz", classes=np.array(["c1"]), probs=probs)
    reading = segment_state.Reading("region_probs", REGIONS_FOLDER, ["c1"], 0.3, 0.5, 0.5, {}, True)
    whole = segment_state.guesses_of(folder / "a.npz", reading, (16, 8), 0.8)
    parts = segment_state.guesses_of(folder / "a.npz", reading, (16, 8), 0.8, split=True)
    assert len(whole) == 1
    assert [(round(item.score, 2), item.level, int(item.mask.sum())) for item in parts] == [
        (0.6, "uncertain", 40),
        (0.9, "likely", 32),
    ]


def test_split_guesses_of_an_object_keep_its_score_and_leave_specks_out(tmp_path):
    mask = np.zeros((40, 50), dtype=bool)
    mask[1:11, 1:11] = True  # background first, as the runs start
    mask[20:30, 30:45] = True
    mask[39, 49] = True  # a speck: under 0.1% of the image
    flat = mask.ravel(order="F")
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], change, [flat.size])))
    folder = tmp_path / INSTANCES_FOLDER
    folder.mkdir()
    np.savez(
        folder / "a.npz",
        size=np.array([40, 50], dtype=np.int32),
        classes=np.array(["c1"]),
        scores=np.array([0.7], dtype=np.float32),
        counts=counts.astype(np.int64),
        offsets=np.array([0, len(counts)], dtype=np.int64),
    )
    reading = segment_state.Reading("instance_masks", INSTANCES_FOLDER, ["c1"], 0.3, 0.5, 0.5, {}, True)
    parts = segment_state.guesses_of(folder / "a.npz", reading, (50, 40), 0.5, split=True)
    assert [(round(item.score, 2), int(item.mask.sum())) for item in parts] == [(0.7, 150), (0.7, 100)]


def test_the_summary_of_an_answer_keeps_the_box_and_the_area_but_no_pixels():
    mask = np.zeros((10, 20), dtype=bool)
    mask[2:6, 5:15] = True
    summary = segment_state.summary_of([MaskGuess("c1", mask, 0.5, "likely")], 3, "j1")
    assert summary == {
        "masks": [
            {"class": "c1", "score": 0.5, "level": "likely", "bbox": [0.25, 0.2, 0.5, 0.4], "area": 0.2}
        ],
        "model": 3,
        "run": "j1",
    }


def test_the_learn_state_counts_the_objects_of_the_images_marked_complete(kit):
    empty = segment_state.segment_learn_state(kit.images, kit.labels, kit.pid, SEGMENTATION)
    assert (empty.unit, empty.can_learn, empty.support, empty.latest) == ("objects", False, 0, None)
    kit.populate(teach=3, unlabelled=1)
    state = segment_state.segment_learn_state(kit.images, kit.labels, kit.pid, SEGMENTATION)
    assert state.per_class == dict.fromkeys(kit.class_ids, 3)
    assert (state.support, state.classes_ready, state.can_learn, state.new_since_last) == (3, 2, True, 0)
    kit.scheduler.wait(kit.train().id, WAIT)
    kit.populate(teach=2, unlabelled=0)
    later = segment_state.segment_learn_state(kit.images, kit.labels, kit.pid, SEGMENTATION)
    assert (later.latest, later.support, later.new_since_last) == (1, 5, 2)
    with pytest.raises(TypeNotAvailable):
        segment_state.segment_learn_state(kit.images, kit.labels, kit.pid, "classification")


def test_no_order_is_kept_while_it_is_off_nor_for_a_version_of_objects(kit, monkeypatch):
    assert segment.WRITES_ORDER is False  # the replay found no steady saving (docs/models/segmentation.md)
    kit.populate(teach=6, unlabelled=2)
    monkeypatch.setattr(segment, "WRITES_ORDER", True)
    monkeypatch.setattr(segment_state, "WRITES_ORDER", True)
    kit.scheduler.wait(kit.train().id, WAIT)
    assert read_order(kit.project_dir, 1) is None
    monkeypatch.setattr(segment, "WRITES_ORDER", False)
    monkeypatch.setattr(segment_state, "WRITES_ORDER", False)
    kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    assert read_order(kit.project_dir, 2) is None


def dense_card(**changes):
    card = {"number": 1, "family": "sem-memory-dense", "variant": "vitb14", "params": {"resolution": 448}}
    return {**card, **changes}


def test_the_choice_of_a_version_names_the_backbone_of_its_variant(tmp_path, monkeypatch):
    monkeypatch.setattr(detect_choice, "require_consent_all", lambda root, parts, consent: None)
    family = Families().get("sem-memory-dense")
    choice = segment_state.version_choice(tmp_path, family, dense_card(), "cpu")
    assert [(component.id, variant.id) for component, variant in choice.parts] == [("dinov2", "vitb14")]
    assert (choice.variant["id"], choice.device, choice.params) == ("vitb14", "cpu", {"resolution": 448})
    fake = Families().get("fake-semantic")
    card = dense_card(family="fake-semantic", variant="mean")
    assert segment_state.version_choice(tmp_path, fake, card, "cpu").parts == ()


def test_the_choice_of_a_version_never_downloads_the_weights_it_lost(tmp_path):
    family = Families().get("sem-memory-dense")
    with pytest.raises(WeightsConsentRequired):
        segment_state.version_choice(tmp_path, family, dense_card(), "cpu")


def test_the_choice_of_a_fine_tuned_version_needs_no_downloaded_weights(tmp_path):
    family = Families().get("sem-finetune-unet")
    card = dense_card(family="sem-finetune-unet", variant="resnet34")
    choice = segment_state.version_choice(
        tmp_path, family, card, "cpu"
    )  # the cache is empty: nothing is asked
    assert [(component.id, variant.id) for component, variant in choice.parts] == [("resnet", "r34")]


def baseline_reading(kit: SegmentKit, folder: Path) -> segment_measure.Reading:
    """Read the reference of the kit with the files of a position prior in ``folder``."""
    return segment_measure.Reading(
        kit.labels,
        kit.project_dir,
        kit.pid,
        SEGMENTATION,
        kit.images.load(kit.pid),
        folder,
        kit.class_ids,
        dict.fromkeys(kit.class_ids, 0.5),
        0.5,
    )


def test_the_baseline_writes_the_prior_only_for_the_images_it_measures(kit, tmp_path, monkeypatch):
    monkeypatch.setattr(segment_measure, "SUBSET_CAP", 5)
    held = kit.add_reference(12)
    entries = open_entries(kit.labels, kit.pid, SEGMENTATION)
    lines = [
        {"w": 80, "h": 60, "objects": [{"kind": "polygon", "class": kit.class_ids[1], "points": TRIANGLE}]}
    ]
    now = baseline_reading(kit, tmp_path / "now")
    found = segment_state.measure_baseline(now, "region_probs", lines, entries, {}, [])
    chosen = segment_measure.choose_reference(now, entries, [], {})
    assert {path.stem for path in now.folder.glob("*.npz")} == set(chosen.ids) and len(chosen.ids) == 5
    every = baseline_reading(kit, tmp_path / "every")  # as it was: a prior for every reference image
    write_prior(every.folder, held, kit.class_ids, position_prior(lines, kit.class_ids))
    before = segment_measure.measure_reference(every, "region_probs", entries, {}, 0.0, [])
    assert found is not None and found.summary == before.summary and found.images == before.images
    assert found.summary["subset"] == {"total": 12, "used": 5, "cap": 5}
    assert segment_state.measure_baseline(now, "instance_masks", lines, entries, {}, []) is None
