import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import answer_of

from continuous_learning.core.errors_ml import (
    DetectionClassesMissing,
    DetectionVersionMissing,
    SuggestionChanged,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shapes import MASK, ShapeInput
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core import operation
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.learning import finetune
from continuous_learning.ml.learning.auto_learn import AutoLearn, AutoMemory
from continuous_learning.ml.learning.auto_learn_setting import AutoLearnSetting, write_auto_learn
from continuous_learning.ml.learning.auto_learn_state import MIN_BOX_SUPPORT
from continuous_learning.ml.segmentation import predict, segment
from continuous_learning.ml.segmentation import state as segment_state
from continuous_learning.ml.segmentation.derived import (
    boxes_of,
    coverage,
    derives,
    is_stale,
    read_source,
    source_ready,
)
from continuous_learning.ml.versions.models import list_cards, write_card
from continuous_learning.ml.versions.versions import list_runs, read_answers, write_answers, write_current
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WAIT = 60
FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)
FAMILY = "ins-derived-boxsam"
NAMES = ("Scratch", "Dent")


class DerivedKit:
    """A project with a detection and a segmentation type; the derived family runs on the fake SAM."""

    def __init__(self, workspace, folder: Path, make_image, monkeypatch) -> None:
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()
        self.devices = DeviceProbe(Path(sys.executable), ["numpy"])
        self.families = Families()
        self.families.families[FAMILY] = replace(
            self.families.get(FAMILY), requires=("numpy",), components=()
        )
        monkeypatch.setattr(
            operation, "worker_spec", lambda *args: {**finetune.worker_spec(*args), "test": {"fake": True}}
        )
        self.folder, self.make_image, self.seed = folder, make_image, 0
        self.pid = self.projects.create("Parts", types=["detection", "segmentation"]).id
        self.detector = {n: self.classes.add(self.pid, n, annotation_type="detection").id for n in NAMES}
        self.shapes_of = {n: self.classes.add(self.pid, n, annotation_type="segmentation").id for n in NAMES}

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

    def label(self, ids: list[str]) -> None:
        pixels = np.zeros((60, 80), dtype=bool)
        pixels[6:24, 8:32] = True
        for image_id in ids:
            self.labels.set_shapes(
                self.pid,
                image_id,
                [ShapeInput(None, self.shapes_of["Scratch"], MASK, mask=pixels)],
                0,
                annotation_type="segmentation",
                complete=True,
            )

    def detection_version(self, ids: list[str], number: int = 1, class_ids=None) -> None:
        """Write a detection version by hand: its card and the boxes it answered for ``ids``."""
        card = {
            "type": "detection",
            "family": "det-finetune-rfdetr",
            "variant": "nano",
            "classes": class_ids or list(self.detector.values()),
            "licences": ["Apache-2.0"],
            "research_only": False,
            "artefact": {"kind": "weights", "files": []},
        }
        write_card(self.project_dir, number, card)
        box = {
            "class": self.detector["Scratch"],
            "bbox": [0.1, 0.1, 0.4, 0.3],
            "score": 0.9,
            "level": "likely",
        }
        other = {**box, "class": self.detector["Dent"], "bbox": [0.5, 0.5, 0.3, 0.3]}
        write_answers(
            self.project_dir, number, {i: {"boxes": [box, other], "model": number, "run": "r"} for i in ids}
        )
        write_current(self.project_dir, "detection", number)

    def train(self, **options):
        return segment.submit_train(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.pid,
            family_id=FAMILY,
            device="cpu",
            limits=FAST,
            **options,
        )

    def segmentation_card(self) -> dict:
        return [item for item in list_cards(self.project_dir) if item["type"] == "segmentation"][0]


@pytest.fixture
def kit(tmp_path, make_image, monkeypatch):
    with Workspace.open(tmp_path / "ws") as workspace:
        made = DerivedKit(workspace, tmp_path / "src", make_image, monkeypatch)
        yield made
        made.scheduler.shutdown()


def test_the_family_derives_from_a_detection_version_and_is_a_segmenter():
    family = Families().get(FAMILY)
    assert derives(family) and segment.is_segmenter(family)
    assert not derives(Families().get("fake-instance"))


def test_without_a_current_detection_version_it_cannot_run(kit):
    assert source_ready(kit.images, kit.pid) is False
    with pytest.raises(DetectionVersionMissing):
        read_source(kit.images, kit.pid, "segmentation")
    with pytest.raises(DetectionVersionMissing):
        kit.train()
    assert (
        segment_state.segment_learn_state(kit.images, kit.labels, kit.pid, "segmentation").detection_ready
        is False
    )


def test_the_source_maps_the_classes_by_name_and_gives_the_boxes_with_the_class_of_the_type(kit):
    ids = kit.add_images(2)
    kit.detection_version(ids, class_ids=[kit.detector["Scratch"]])
    source = read_source(kit.images, kit.pid, "segmentation")
    assert source.classes == {kit.detector["Scratch"]: kit.shapes_of["Scratch"]}
    assert source.pointer()["version"] == 1 and source.pointer()["licences"] == ["Apache-2.0"]
    found = boxes_of(source)
    assert set(found) == set(ids) and [item["class"] for item in found[ids[0]]] == [kit.shapes_of["Scratch"]]
    assert source_ready(kit.images, kit.pid) is True


def test_the_coverage_counts_the_images_kept_to_measure_the_detection_version_answered(kit):
    assert coverage(kit.images, kit.labels, kit.pid, "segmentation") is None  # no detection version yet
    kept = kit.add_images(3)
    pixels = np.zeros((60, 80), dtype=bool)
    pixels[6:24, 8:32] = True
    shape = ShapeInput(None, kit.shapes_of["Scratch"], MASK, mask=pixels)
    for image_id in kept:
        answer_of(
            kit.labels.import_shape_reference_batch(
                kit.pid,
                [ObjectImport(image_id, (shape,), True)],
                "measure_all",
                annotation_type="segmentation",
            )
        )
    kit.detection_version(kept[:1])  # the other two teach the detection version: it gave them no answer
    assert coverage(kit.images, kit.labels, kit.pid, "segmentation") == {
        "model": 1,
        "reference": 3,
        "answered": 1,
    }


def test_a_detection_version_with_no_class_in_common_is_refused(kit):
    crack = kit.classes.add(kit.pid, "Crack", annotation_type="detection").id
    kit.detection_version(kit.add_images(1), class_ids=[crack])
    with pytest.raises(DetectionClassesMissing):
        read_source(kit.images, kit.pid, "segmentation")


def test_a_training_turns_the_boxes_into_masks_and_the_card_points_to_its_source(kit):
    taught = kit.add_images(6)
    kit.label(taught)
    unlabelled = kit.add_images(3)
    kit.detection_version(taught + unlabelled)
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    card = kit.segmentation_card()
    assert (card["family"], card["approach"], card["output"]) == (FAMILY, "derived", "instance_masks")
    assert card["source"]["version"] == 1 and card["source"]["family"] == "det-finetune-rfdetr"
    assert card["licences"] == ["Apache-2.0"] and card["research_only"] is False
    assert card["artefact"]["kind"] == "none" and card["artefact"]["files"] == []
    assert card["split"]["train"] == 0 and card["split"]["validation"] == 6
    answers = read_answers(kit.project_dir, card["number"])
    assert set(answers) == set(unlabelled) and answers[unlabelled[0]]["masks"]
    assert {item["class"] for item in answers[unlabelled[0]]["masks"]} <= set(kit.shapes_of.values())
    record = kit.labels.get(kit.pid, unlabelled[0], annotation_type="segmentation")
    assert record.suggestions and {item["kind"] for item in record.suggestions} == {"mask"}
    assert is_stale(kit.project_dir, card, True) is False


def test_a_newer_current_detection_version_makes_the_derived_version_stale(kit):
    taught = kit.add_images(4)
    kit.label(taught)
    kit.detection_version(taught)
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    card = kit.segmentation_card()
    kit.detection_version(taught, number=9)
    assert is_stale(kit.project_dir, card, True) is True
    assert is_stale(kit.project_dir, {"type": "segmentation"}, True) is False
    # a version of boxes derived from regions follows a region version, not a detection one
    assert is_stale(kit.project_dir, {"source": {"type": "segmentation", "model": 1}}, True) is False


def test_predicting_again_reads_the_pinned_source_and_a_version_without_one_cannot(kit):
    taught = kit.add_images(4)
    kit.label(taught)
    unlabelled = kit.add_images(2)
    kit.detection_version(taught + unlabelled)
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"
    number = kit.segmentation_card()["number"]
    write_current(kit.project_dir, "segmentation", number)
    kit.detection_version(taught + unlabelled, number=9)  # a newer source: the version keeps reading its own
    job = predict.submit_predict(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, device="cpu", limits=FAST
    )
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["predicted"] == len(unlabelled) and done.result["current"] is True
    assert segment_state.predictable(kit.families.get(FAMILY), {"artefact": {"files": []}}) is False


def test_a_derived_version_is_learned_again_on_its_own_after_n_new_complete_images(kit):
    kit.label(kit.add_images(MIN_BOX_SUPPORT))
    kit.detection_version(list(kit.images.load(kit.pid)))
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"
    write_auto_learn(kit.project_dir, "segmentation", AutoLearnSetting(True, 5))
    auto = AutoLearn(
        AutoMemory(), kit.scheduler, kit.images, kit.labels, Components(), kit.devices, families=kit.families
    )
    kit.label(kit.add_images(4))
    assert auto.check(kit.pid, "segmentation").state == "counting"
    kit.label(kit.add_images(1))
    kit.detection_version(list(kit.images.load(kit.pid)), number=9)
    assert auto.check(kit.pid, "segmentation").state == "queued"
    (job,) = [item for item in kit.scheduler.list(kit.pid) if item.params.get("origin") == "auto"]
    assert job.params["family"] == FAMILY
    assert kit.scheduler.wait(job.id, WAIT).state == "done", job.id
    origins = sorted(run["origin"] for run in list_runs(kit.project_dir, "segmentation"))
    assert origins == ["auto", "train"]
    assert [card["source"]["version"] for card in list_cards(kit.project_dir, "segmentation")] == [1, 9]


def test_an_answer_to_a_suggestion_of_an_older_derived_version_is_refused_and_writes_nothing(kit):
    kit.label(kit.add_images(4))
    unlabelled = kit.add_images(2)
    kit.detection_version(list(kit.images.load(kit.pid)))
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"
    shown = kit.labels.get(kit.pid, unlabelled[0], annotation_type="segmentation")
    first_run = shown.suggestions[0]["run"]
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"  # a newer version replaces the suggestion
    with pytest.raises(SuggestionChanged):
        kit.labels.review(
            kit.pid,
            unlabelled[0],
            shown.rev,
            [ReviewOp("s1", "accept")],
            annotation_type="segmentation",
            run=first_run,
        )
    after = kit.labels.get(kit.pid, unlabelled[0], annotation_type="segmentation")
    assert after.objects == () and after.suggestions[0]["run"] != first_run
