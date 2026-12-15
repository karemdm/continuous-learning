import sys
from dataclasses import replace
from pathlib import Path

import pytest

from continuous_learning.core.errors_ml import DerivedSourceMissing
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.detection import derived
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.versions.models import version_dir, write_card
from continuous_learning.ml.versions.versions import write_current
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects


class Kit:
    """A project with a type of boxes, one of segmentation and one of anomaly, and the in-tree catalogue."""

    def __init__(self, workspace, probe) -> None:
        self.projects = Projects(workspace)
        self.pid = self.projects.create("Parts", types=["detection", "segmentation", "anomaly"]).id
        self.classes = Classes(self.projects, lambda *_: 0)
        self.families = Families()
        self.dir = self.projects.path_of(self.pid)
        self.probe = probe

    def add_classes(self, annotation_type, *names):
        return [self.classes.add(self.pid, name, annotation_type=annotation_type).id for name in names]

    def add_version(self, number, family="fake-semantic", files=("weights/fake.json",)):
        folder = version_dir(self.dir, number)
        folder.mkdir(parents=True, exist_ok=True)
        card = {
            "type": "segmentation",
            "family": family,
            "variant": "mean",
            "params": {},
            "classes": [],
            "artefact": {"kind": "weights", "files": list(files)},
        }
        write_card(self.dir, number, card)

    def relax(self, family_id):
        """Let a family run on a probe that has only numpy (its worker is not run here)."""
        self.families.families[family_id] = replace(self.families.families[family_id], requires=())

    def open(self, number=None, mapped=None, kind="segmentation"):
        return derived.open_source(
            self.projects.get(self.pid),
            self.dir,
            self.families,
            Components(),
            "detection",
            self.probe,
            "cpu",
            number,
            mapped,
            kind,
        )


@pytest.fixture(scope="module")
def probe():
    return DeviceProbe(Path(sys.executable), ["numpy"]).get()


@pytest.fixture
def kit(tmp_path, probe):
    with Workspace.open(tmp_path / "ws") as workspace:
        yield Kit(workspace, probe)


def test_only_a_family_of_approach_derived_that_gives_boxes_derives(kit):
    assert derived.is_derived(kit.families.get("det-derived-regions"))
    assert not derived.is_derived(kit.families.get("det-matching-ntt"))
    assert not derived.is_derived(kit.families.get("fake-detect"))


def test_classes_are_paired_by_name_ignoring_case(kit):
    boxes = kit.add_classes("detection", "Scratch", "Dent", "Hole")
    regions = kit.add_classes("segmentation", "scratch", "DENT")
    paired = derived.class_map(kit.projects.get(kit.pid), "detection")
    assert paired == {boxes[0]: regions[0], boxes[1]: regions[1]}


def test_the_current_version_is_picked_else_the_newest_usable_one(kit):
    kit.add_version(1)
    kit.add_version(2)
    kit.add_version(3, files=())  # kept no artefact: not usable
    kit.add_version(4, family="fake-detect")  # not a region family
    assert derived.latest_region_version(kit.dir, kit.families) == 2
    write_current(kit.dir, "segmentation", 1)
    assert derived.latest_region_version(kit.dir, kit.families) == 1


def test_no_region_version_gives_the_reason(kit):
    assert derived.latest_region_version(kit.dir, kit.families) is None
    with pytest.raises(DerivedSourceMissing) as error:
        kit.open()
    assert error.value.params["reason"] == derived.NO_VERSION


def test_no_class_in_common_gives_the_reason(kit):
    kit.add_classes("detection", "Scratch")
    kit.add_classes("segmentation", "Stain")
    kit.add_version(1)
    with pytest.raises(DerivedSourceMissing) as error:
        kit.open()
    assert error.value.params["reason"] == derived.NO_COMMON_CLASS


def test_a_deleted_source_version_gives_the_reason(kit):
    kit.add_classes("detection", "Scratch")
    with pytest.raises(DerivedSourceMissing) as error:
        kit.open(number=9, mapped={"c001": "c002"})
    assert error.value.params["reason"] == derived.SOURCE_DELETED


def test_the_source_describes_itself_for_the_card(kit):
    boxes = kit.add_classes("detection", "Scratch")
    regions = kit.add_classes("segmentation", "Scratch")
    kit.add_version(1)
    source = kit.open()
    assert source.describe() == {
        "type": "segmentation",
        "model": 1,
        "family": "fake-semantic",
        "variant": "mean",
        "class_map": {boxes[0]: regions[0]},
    }


def test_a_recorded_class_map_is_kept(kit):
    kit.add_classes("detection", "Scratch")
    kit.add_version(1)
    assert kit.open(number=1, mapped={"c001": "c009"}).class_map == {"c001": "c009"}


def test_a_card_is_stale_when_the_source_changes_and_never_without_one(kit):
    kit.add_version(1)
    card = {"source": {"model": 1}}
    assert not derived.stale(kit.dir, kit.families, card)
    kit.add_version(2)
    assert derived.stale(kit.dir, kit.families, card)
    assert not derived.stale(kit.dir, kit.families, {"family": "fake-detect"})
    # issue #1529: a segmentation version derived from boxes follows a detection version, not a region one
    assert not derived.stale(kit.dir, kit.families, {"source": {"type": "detection", "version": 1}})


def test_availability_gives_the_state_the_picker_reads(kit):
    project = kit.projects.get(kit.pid)
    check = derived.availability
    assert check(project, kit.dir, kit.families, "detection") == {
        "available": False,
        "reason": "no_version",
        "model": None,
    }
    kit.add_classes("detection", "Scratch")
    kit.add_version(1)
    assert check(kit.projects.get(kit.pid), kit.dir, kit.families, "detection")["reason"] == "no_common_class"
    kit.add_classes("segmentation", "scratch")
    assert check(kit.projects.get(kit.pid), kit.dir, kit.families, "detection") == {
        "available": True,
        "reason": None,
        "model": 1,
    }


def add_anomaly_version(
    kit, number, family="ano-anomalydino", median=0.1, threshold=0.5, files=("bank.npz",)
):
    folder = version_dir(kit.dir, number)
    folder.mkdir(parents=True, exist_ok=True)
    write_card(
        kit.dir,
        number,
        {
            "type": "anomaly",
            "family": family,
            "variant": "vits14",
            "params": {"resolution": 224},
            "artefact": {"kind": "bank", "files": list(files)},
            "levels": {"threshold": threshold, "median": median},
        },
    )


def test_an_anomaly_source_pairs_only_a_defect_class_with_a_namesake_and_never_the_normal_class(kit):
    boxes = kit.add_classes("detection", "Normal", "Defect", "Scratch")
    project = kit.projects.get(kit.pid)
    assert derived.class_map(project, "detection", "anomaly") == {boxes[1]: derived.ABNORMAL}
    assert derived.class_map(project, "detection") == {}


def test_a_version_of_an_anomaly_family_is_usable_with_a_threshold_and_an_artefact(kit):
    add_anomaly_version(kit, 1)
    add_anomaly_version(kit, 2, files=())
    add_anomaly_version(kit, 3, threshold=None)
    add_anomaly_version(kit, 4, family="cls-memory-dinov2")
    assert derived.latest_region_version(kit.dir, kit.families, "anomaly") == 1
    write_current(kit.dir, "anomaly", 1)
    assert derived.latest_region_version(kit.dir, kit.families, "anomaly") == 1
    assert derived.latest_region_version(kit.dir, kit.families) is None


def test_the_kind_of_source_is_what_was_recorded_then_asked_then_the_one_that_exists(kit):
    check = derived.kind_of_source
    assert (
        check(kit.dir, kit.families, "auto") == "segmentation"
    )  # nothing exists: regions, which will say so
    add_anomaly_version(kit, 1)
    assert check(kit.dir, kit.families, "auto") == "anomaly"
    assert check(kit.dir, kit.families, "regions") == "segmentation"
    kit.add_version(2)
    assert check(kit.dir, kit.families, "auto") == "segmentation"
    assert check(kit.dir, kit.families, "anomaly") == "anomaly"
    assert check(kit.dir, kit.families, "regions", "anomaly") == "anomaly"
    assert check(kit.dir, kit.families, "anomaly", "segmentation") == "segmentation"


def test_an_anomaly_source_describes_its_plane_scale_and_networks(kit):
    kit.relax("ano-anomalydino")
    boxes = kit.add_classes("detection", "Defect")
    add_anomaly_version(kit, 1, median=0.2, threshold=0.6)
    source = kit.open(kind="anomaly")
    assert source.kind == "anomaly" and source.scale == (0.2, 0.6) and source.classes == ["abnormal"]
    assert source.class_map == {boxes[0]: "abnormal"}
    assert source.weights == version_dir(kit.dir, 1) / "bank.npz"
    assert [component.id for component, _ in source.parts] == ["dinov2"]
    assert source.describe() == {
        "type": "anomaly",
        "model": 1,
        "family": "ano-anomalydino",
        "variant": "vits14",
        "class_map": {boxes[0]: "abnormal"},
    }


def test_the_networks_of_an_anomaly_source_include_the_extra_files_of_its_variant(kit):
    family = kit.families.get("ano-efficientad")
    variant = family.variants[0]
    parts = derived.source_parts(Components(), family, variant)
    assert [component.id for component, _ in parts] == ["efficientad", "imagenette"]
    assert (
        derived.source_parts(Components(), kit.families.get("det-derived-regions"), {"id": "components"})
        == ()
    )


def test_an_anomaly_source_without_a_namesake_or_a_version_gives_the_reason(kit):
    with pytest.raises(DerivedSourceMissing) as error:
        kit.open(kind="anomaly")
    assert error.value.params["reason"] == derived.NO_VERSION
    kit.add_classes("detection", "Scratch")
    add_anomaly_version(kit, 1)
    with pytest.raises(DerivedSourceMissing) as error:
        kit.open(kind="anomaly")
    assert error.value.params["reason"] == derived.NO_COMMON_CLASS


def test_a_card_that_follows_an_anomaly_version_is_stale_when_a_newer_one_exists(kit):
    add_anomaly_version(kit, 1)
    card = {"source": {"type": "anomaly", "model": 1}}
    assert not derived.stale(kit.dir, kit.families, card)
    add_anomaly_version(kit, 2)
    assert derived.stale(kit.dir, kit.families, card)
    kit.add_version(5)  # a region version does not change what an anomaly card follows
    assert not derived.stale(kit.dir, kit.families, {"source": {"type": "anomaly", "model": 2}})


def test_availability_counts_an_anomaly_version_too(kit):
    check = derived.availability
    kit.add_classes("detection", "Defect")
    add_anomaly_version(kit, 1)
    assert check(kit.projects.get(kit.pid), kit.dir, kit.families, "detection") == {
        "available": True,
        "reason": None,
        "model": 1,
    }
