import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_ml import FamilyNotTrainable, NotEnoughNormal
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly import anomaly_learn
from continuous_learning.ml.anomaly.anomaly import MIN_NORMAL, Levels, Threshold
from continuous_learning.ml.anomaly.anomaly_learn import (
    BY_IMAGE,
    BY_NEAR_DUPLICATE,
    BY_PART,
    MAPS_FOLDER,
    MIN_NORMAL_TO_LEARN,
    NEED_NORMAL,
    NEED_NORMAL_FOR_SUGGESTIONS,
    bank_ids,
    choose,
    component_spec,
    defect_class_of,
    folders_are_parts,
    guess_of,
    learn_state,
    leave_out_groups,
    measure_anomaly,
    minimum_normal,
    normal_class,
    part_groups,
    parts_were_used,
    share,
    submit_learn,
)
from continuous_learning.ml.anomaly.compare_anomaly import read_reference_scores
from continuous_learning.ml.components import Components
from continuous_learning.ml.devices import DeviceProbe
from continuous_learning.ml.families import Families
from continuous_learning.ml.models import list_cards, version_dir, write_card
from continuous_learning.ml.runner import RUN_SCRIPT
from continuous_learning.ml.versions import list_runs, read_answers, read_order
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.project_models import ANOMALY
from continuous_learning.projects.projects import Projects

FAKE_ANOMALY = Path(__file__).parents[1] / "fake_anomaly.py"
TYPE = ANOMALY


def anomaly_families():
    """The in-tree catalogue where ``ano-anomalydino`` runs the fake anomaly worker on the fake component."""
    families = Families()
    real = families.families["ano-anomalydino"]
    properties = dict(real.params["properties"])
    properties["delay_ms"] = {"type": "integer", "minimum": 0, "maximum": 5000, "default": 0}
    families.families[real.id] = replace(
        real,
        params={**real.params, "properties": properties},
        worker=FAKE_ANOMALY,
        requires=(),
        components=("fakenet",),
        variants=({"id": "tiny", "label": "Tiny", "default_for": ["cpu"]},),
    )
    return families


def write_part(path, seed, defect=False):
    rng = np.random.default_rng(seed)
    pixels = np.full((32, 32, 3), 120.0) + rng.normal(0, 4, size=(32, 32, 3))
    if defect:
        pixels[8:24, 8:24] = (240, 20, 20)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(path)
    return path


class AnomalyKit:
    """A project of the anomaly type: parts in folders, Normal views and some defects, the fake worker."""

    def __init__(self, workspace, components, folder):
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()
        self.components = components
        self.devices = DeviceProbe(Path(sys.executable), [])
        self.families = anomaly_families()
        self.folder = folder
        self.pid = self.projects.create("Parts").id
        self.projects.add_type(self.pid, TYPE)
        project = self.projects.get(self.pid)
        self.normal = normal_class(project)
        self.defect = next(item.id for item in project.classes_of(TYPE) if not item.reserved)

    @property
    def project_dir(self):
        return self.projects.path_of(self.pid)

    def add(self, name, part, seed, defect=False):
        path = write_part(self.folder / part / f"{name}.png", seed, defect)
        self.images.ingest(self.pid, [Candidate(path, path.name, part)], lambda *_: None, lambda: False)
        return next(i for i, record in self.images.load(self.pid).items() if record.name == path.name)

    def label(self, image_id, class_id):
        self.labels.set_class(self.pid, image_id, class_id, 0, annotation_type=TYPE)

    def reference(self, image_id, class_id):
        self.labels.import_reference(self.pid, image_id, class_id, "measure_some", annotation_type=TYPE)

    def learn(self, **options):
        job = submit_learn(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.components,
            self.pid,
            **options,
        )
        return self.scheduler.wait(job.id, timeout=60)


@pytest.fixture
def kit(tmp_path, fake_components):
    with Workspace.open(tmp_path / "ws") as workspace:
        made = AnomalyKit(workspace, fake_components, tmp_path / "src")
        yield made
        made.scheduler.shutdown()


def populate(kit, normal=10, defects=3, open_normal=4, open_defects=3, kept=4):
    """Normal views in parts of two, labelled defects, images nobody labelled and images kept to measure."""
    seed = 0
    made = {"normal": [], "defect": [], "open": [], "kept": []}
    for index in range(normal):
        seed += 1
        image_id = kit.add(f"n{index}", f"part{index // 2}", seed)
        kit.label(image_id, kit.normal)
        made["normal"].append(image_id)
    for index in range(defects):
        seed += 1
        image_id = kit.add(f"d{index}", f"dpart{index}", seed, defect=True)
        kit.label(image_id, kit.defect)
        made["defect"].append(image_id)
    for index in range(open_normal + open_defects):
        seed += 1
        made["open"].append(kit.add(f"o{index}", f"opart{index}", seed, defect=index >= open_normal))
    for index in range(kept):
        seed += 1
        broken = index % 2 == 1
        image_id = kit.add(f"k{index}", f"kpart{index}", seed, defect=broken)
        kit.reference(image_id, kit.defect if broken else kit.normal)
        made["kept"].append(image_id)
    return made


def test_folders_are_parts_when_the_normal_images_spread_over_many():
    assert folders_are_parts([f"kos{index // 8}" for index in range(80)])
    assert not folders_are_parts(["MT_Free"] * 80)
    assert not folders_are_parts(["a", "b", "c", "d"] * 3)  # fewer than MIN_NORMAL folders
    assert not folders_are_parts(["big"] * 10 + ["a", "b", "c", "d", "e"])  # one folder holds most


def test_leave_out_groups_join_the_part_and_its_near_duplicates():
    ids = [f"i{index}" for index in range(12)]
    folders = {image_id: f"part{index // 2}" for index, image_id in enumerate(ids)}
    near = {"i1": "i1", "i2": "i1"}  # a near-duplicate across two parts joins them
    groups, how = leave_out_groups(ids, folders, near)
    assert how == BY_PART
    assert groups["i0"] == groups["i1"] == groups["i2"] == groups["i3"] == "i0"
    assert groups["i4"] == groups["i5"] != groups["i0"]


def test_leave_out_groups_fall_back_to_near_duplicates_then_to_the_image():
    ids = ["a", "b", "c"]
    groups, how = leave_out_groups(ids, dict.fromkeys(ids, "MT_Free"), {"a": "a", "b": "a"})
    assert how == BY_NEAR_DUPLICATE and groups == {"a": "a", "b": "a", "c": "c"}
    groups, how = leave_out_groups(ids, {}, dict.fromkeys(ids, "a"))
    assert how == BY_IMAGE and groups == {"a": "a", "b": "b", "c": "c"}


def test_part_groups_resample_the_part_when_the_folders_are_parts_else_the_near_duplicates():
    ids = ["a", "b", "c", "d"]
    folders = {"a": "p1", "b": "p1", "c": "p2", "d": "p3"}
    near = {"c": "x", "d": "x"}
    assert part_groups(ids, folders, near, True) == {"a": "a", "b": "a", "c": "c", "d": "c"}
    assert part_groups(ids, folders, near, False) == {"a": "a", "b": "b", "c": "x", "d": "x"}


def test_parts_were_used_reads_the_rule_of_the_bank_from_the_cards(tmp_path):
    write_card(tmp_path, 1, {"type": ANOMALY, "bank": {"left_out": BY_NEAR_DUPLICATE}})
    write_card(tmp_path, 2, {"type": ANOMALY, "bank": {"left_out": BY_PART}})
    assert parts_were_used(tmp_path, ANOMALY, [1]) is False
    assert parts_were_used(tmp_path, ANOMALY, [1, 2]) is True


def test_share_gives_a_wilson_interval_around_the_share():
    found = share(8, 10)
    assert found["value"] == 0.8 and found["low"] < 0.8 < found["high"] and found["n"] == 10
    assert share(0, 0)["value"] is None


def test_measure_anomaly_adds_the_shares_at_the_threshold():
    scores = [0.1] * 10 + [0.9] * 9 + [0.05]
    abnormal = [False] * 10 + [True] * 10
    measured = measure_anomaly(scores, abnormal, [str(index) for index in range(20)], 0.5)
    shares = measured["at_threshold"]
    assert (shares["defects_found"]["hits"], shares["defects_found"]["n"]) == (9, 10)
    assert shares["normal_flagged"]["hits"] == 0
    assert "at_threshold" not in measure_anomaly(scores, abnormal, ["g"] * 20, None)
    assert "at_threshold" not in measure_anomaly(scores[:5], abnormal[:5], ["g"] * 5, 0.5)


def levels_for(likely_abnormal=0.8, likely_normal=0.2):
    return Levels(Threshold(0.5, 0.3, 10), likely_abnormal, likely_normal, {}, {}, None, None)


def test_guess_of_gives_the_side_the_level_and_the_other_side_to_fall_back_on():
    abnormal = guess_of(0.9, levels_for(), "n", ("d", True), 2, "j1")
    assert (abnormal["class"], abnormal["level"], abnormal["model"]) == ("d", "likely", 2)
    assert [item["class"] for item in abnormal["top"]] == ["d", "n"]
    assert guess_of(0.9, levels_for(), "n", ("d", False), 2, "j1")["level"] == "uncertain"
    normal = guess_of(0.1, levels_for(), "n", ("d", True), 2, "j1")
    assert (normal["class"], normal["level"]) == ("n", "likely")
    assert [item["class"] for item in normal["top"]] == ["n", "d"]
    assert guess_of(0.4, levels_for(), "n", ("d", True), 2, "j1")["level"] == "uncertain"


def test_defect_class_of_one_class_several_and_nearest():
    assert defect_class_of("i", ["d1"], {}) == ("d1", True)
    assert defect_class_of("i", ["d1", "d2"], {}) == ("d1", False)
    assert defect_class_of("i", ["d1", "d2"], {"i": "d2"}) == ("d2", False)


def test_learn_state_says_what_normal_images_are_missing(kit):
    state = learn_state(kit.images, kit.labels, kit.pid)
    assert (state.can_learn, state.reason, state.needed, state.unit) == (False, NEED_NORMAL, 1, "images")
    for index in range(3):
        kit.label(kit.add(f"n{index}", f"p{index}", index), kit.normal)
    state = learn_state(kit.images, kit.labels, kit.pid)
    assert (state.can_learn, state.reason, state.needed) == (
        True,
        NEED_NORMAL_FOR_SUGGESTIONS,
        MIN_NORMAL - 3,
    )
    for index in range(3, 5):
        kit.label(kit.add(f"n{index}", f"p{index}", index), kit.normal)
    state = learn_state(kit.images, kit.labels, kit.pid)
    assert (state.reason, state.needed, state.per_class[kit.normal], state.latest) == (None, None, 5, None)


def test_submit_refuses_without_a_normal_image_and_a_family_that_is_not_anomaly(kit):
    with pytest.raises(NotEnoughNormal):
        submit_learn(
            kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.components, kit.pid
        )
    with pytest.raises(FamilyNotTrainable):
        choose(kit.families, kit.devices, kit.components, "cls-memory-dinov2")


def test_a_family_that_works_from_prompts_needs_no_normal_image(kit):
    assert minimum_normal(Families().get("ano-winclip")) == 0
    assert minimum_normal(Families().get("ano-anomalydino")) == MIN_NORMAL_TO_LEARN
    state = learn_state(kit.images, kit.labels, kit.pid, minimum=0)
    assert state.can_learn and state.reason is None and state.min_classes == 0
    default = learn_state(kit.images, kit.labels, kit.pid)
    assert not default.can_learn and default.reason == NEED_NORMAL and default.needed == 1


def test_the_component_spec_carries_the_cached_files_of_the_extra_components():
    teacher = Components().get("efficientad")
    penalty = Components().get("imagenette")
    choice = SimpleNamespace(component=teacher, component_variant=teacher.variant("small"))
    plain = component_spec(Path("teacher.zip"), choice)
    assert (
        "extras" not in plain and plain["weights"] == str(Path("teacher.zip")) and plain["model"] == "small"
    )
    named = component_spec(Path("teacher.zip"), choice, {penalty.id: Path("penalty.tgz")})
    assert named["extras"] == {"imagenette": str(Path("penalty.tgz"))}


def test_learn_writes_a_bank_version_with_its_run_suggestions_and_maps(kit):
    made = populate(kit)
    before = {
        image_id: kit.labels.get(kit.pid, image_id, annotation_type=TYPE) for image_id in made["normal"]
    }
    job = kit.learn()
    assert job.state == "done", job.error_code
    card = list_cards(kit.project_dir, TYPE)[-1]
    number = card["number"]
    assert (
        card["artefact"]["kind"] == "bank" and (version_dir(kit.project_dir, number) / "bank.npz").is_file()
    )
    assert card["bank"]["left_out"] == BY_PART and card["bank"]["groups"] == 5
    assert card["support"]["normal"] == 10 and card["support"]["defect"] == 3
    assert card["levels"]["threshold"] is not None and card["measure"]["n"] == 4
    answers = read_answers(kit.project_dir, number)
    assert set(answers) == set(made["open"])  # nothing for an image kept to measure or labelled
    maps = {path.stem for path in (version_dir(kit.project_dir, number) / MAPS_FOLDER).glob("*.npy")}
    assert maps == set(made["open"])
    for image_id in made["kept"]:
        assert not kit.labels.get(kit.pid, image_id, annotation_type=TYPE).suggestions
    flagged = [answers[image_id]["class"] for image_id in made["open"][4:]]
    assert flagged == [kit.defect] * 3
    assert read_order(kit.project_dir, number) is None  # the order did not save labels: none is kept
    kept_scores = read_reference_scores(kit.project_dir, number)
    assert set(kept_scores) == set(made["kept"])
    for image_id, record in before.items():
        after = kit.labels.get(kit.pid, image_id, annotation_type=TYPE)
        assert (after.class_label, after.rev) == (record.class_label, record.rev)
    runs = list_runs(kit.project_dir, TYPE)
    assert len(runs) == 1 and runs[0]["model"] == number and runs[0]["state"] == "done"
    assert runs[0]["kind"] == "memory" and runs[0]["step"] == "writing"


def test_below_five_normal_images_the_bank_is_learned_but_nothing_is_suggested(kit, monkeypatch):
    monkeypatch.setattr(anomaly_learn, "WRITES_ORDER", True)
    made = populate(kit, normal=3, defects=1, kept=0)
    assert kit.learn().state == "done"
    card = list_cards(kit.project_dir, TYPE)[-1]
    assert card["levels"]["threshold"] is None and card["suggested"]["n"] == 0
    assert read_answers(kit.project_dir, card["number"]) == {}
    assert not kit.labels.get(kit.pid, made["open"][0], annotation_type=TYPE).suggestions
    order = read_order(kit.project_dir, card["number"])
    assert sorted(image_id for image_id, _ in order) == sorted(made["open"])
    assert {reason for _, reason in order} == {"variety"}  # no threshold: farthest first only


def test_a_learning_already_queued_is_followed_not_queued_twice(kit):
    populate(kit, kept=0)
    first = submit_learn(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.devices,
        kit.components,
        kit.pid,
        params={"delay_ms": 200},
    )
    second = submit_learn(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.devices,
        kit.components,
        kit.pid,
        params={"delay_ms": 200},
    )
    assert first.id == second.id
    kit.scheduler.cancel(first.id)
    ended = kit.scheduler.wait(first.id, timeout=60)
    assert ended.state in ("cancelled", "done")
    if ended.state == "cancelled":
        assert list_cards(kit.project_dir, TYPE) == []
        assert list_runs(kit.project_dir, TYPE)[0]["state"] == "cancelled"


def reject(kit, image_id):
    record = kit.labels.get(kit.pid, image_id, annotation_type=TYPE)
    kit.labels.review(kit.pid, image_id, record.rev, [ReviewOp("s1", "reject")], annotation_type=TYPE)


def test_a_rejection_flips_the_side_of_its_image_only(kit):
    made = populate(kit)
    assert kit.learn().state == "done"
    abnormal, normal = made["open"][4], made["open"][0]
    reject(kit, abnormal)
    reject(kit, normal)
    assert kit.learn().state == "done"
    card = list_cards(kit.project_dir, TYPE)[-1]
    shown = {
        image_id: kit.labels.get(kit.pid, image_id, annotation_type=TYPE).suggestions[0]
        for image_id in made["open"]
    }
    assert (shown[abnormal]["class"], shown[abnormal]["level"]) == (kit.normal, "uncertain")
    assert (shown[normal]["class"], shown[normal]["level"]) == (kit.defect, "uncertain")
    assert shown[made["open"][5]]["class"] == kit.defect  # an image nobody rejected is still flagged
    assert card["rejections"] == 2
    levels = sum(card["suggested"][level] for level in ("likely", "uncertain", "dont_know"))
    assert levels == card["suggested"]["n"]


def test_a_rejection_never_enters_the_bank(kit):
    made = populate(kit)
    assert kit.learn().state == "done"
    first = list_cards(kit.project_dir, TYPE)[-1]
    for image_id in made["open"]:
        reject(kit, image_id)
    assert kit.learn().state == "done"
    second = list_cards(kit.project_dir, TYPE)[-1]
    assert second["support"] == first["support"] and second["bank"] == first["bank"]
    banked = bank_ids(version_dir(kit.project_dir, second["number"]))
    assert sorted(banked) == sorted(made["normal"])  # only the images a person labelled Normal


def test_rejections_never_change_the_measure(kit):
    made = populate(kit)
    assert kit.learn().state == "done"
    first = list_cards(kit.project_dir, TYPE)[-1]
    for image_id in made["open"]:
        reject(kit, image_id)
    assert kit.learn().state == "done"
    second = list_cards(kit.project_dir, TYPE)[-1]
    assert second["measure"] == first["measure"] and second["levels"] == first["levels"]
    assert read_reference_scores(kit.project_dir, second["number"]) == read_reference_scores(
        kit.project_dir, first["number"]
    )


def test_nearest_defects_uses_the_global_embeddings_of_the_worker():
    vectors = {
        name: np.asarray(row, dtype=np.float32)
        for name, row in {"a": [1.0, 0.0], "b": [0.0, 1.0], "x": [0.9, 0.1], "y": [0.1, 0.9]}.items()
    }
    found = anomaly_learn.nearest_defects(vectors, ["x", "y", "z"], {"a": "d1", "b": "d2"})
    assert found == {"x": "d1", "y": "d2"}
    assert anomaly_learn.nearest_defects(vectors, ["z"], {"a": "d1"}) == {}
    assert anomaly_learn.stack(vectors, []).shape == (0, 0)


def test_read_vectors_normalises_and_refuses_a_file_that_does_not_match(tmp_path):
    assert anomaly_learn.read_vectors(tmp_path, "v.npy", ["a"]) == {}
    np.save(tmp_path / "v.npy", np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float16))
    found = anomaly_learn.read_vectors(tmp_path, "v.npy", ["a", "b"])
    assert np.allclose(found["a"], [0.6, 0.8]) and np.allclose(found["b"], [0.0, 0.0])
    assert anomaly_learn.read_vectors(tmp_path, "v.npy", ["a"]) == {}


def test_bank_ids_reads_the_ids_of_the_bank(tmp_path):
    assert anomaly_learn.bank_ids(tmp_path) == []
    np.savez(tmp_path / "bank.npz", tokens=np.zeros((2, 3)), ids=np.asarray(["n1", "n2"]))
    assert anomaly_learn.bank_ids(tmp_path) == ["n1", "n2"]
    np.savez(tmp_path / "bank.npz", tokens=np.zeros((2, 3)))
    assert anomaly_learn.bank_ids(tmp_path) == []


def test_order_of_leaves_out_images_without_an_embedding_and_gives_reasons():
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((12, 4)).astype(np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    vectors = {f"i{index}": row for index, row in enumerate(rows)}
    candidates = [f"i{index}" for index in range(6, 12)] + ["no_vector"]
    scores = {image_id: 0.1 * index for index, image_id in enumerate(candidates)}
    levels = Levels(Threshold(0.3, 0.1, 6), 0.5, 0.05, {}, {}, None, None)
    guesses = {image_id: {"level": "uncertain"} for image_id in candidates}
    order = anomaly_learn.order_of(
        candidates, scores, guesses, levels, vectors, (["i0", "i1", "i2"], ["i3"]), {}, 1
    )
    assert sorted(image_id for image_id, _ in order) == sorted(candidates[:-1])
    assert {reason for _, reason in order} <= {"unsure", "variety", "looks_new"}
    assert anomaly_learn.order_of(["no_vector"], scores, {}, levels, vectors, ([], []), {}, 1) == []


def test_read_scores_without_the_files_is_empty(tmp_path):
    assert anomaly_learn.read_scores(tmp_path, "s.npy", "ids.json") == {}
    np.save(tmp_path / "s.npy", np.zeros(1))
    (tmp_path / "ids.json").write_text(json.dumps({"no": "list"}), encoding="utf-8")
    assert anomaly_learn.read_scores(tmp_path, "s.npy", "ids.json") == {}


def real_fit(python, folder, items):
    """Run the fit of the real worker (random weights, 56 px, nothing downloaded) and read its scores."""
    spec = {
        "protocol": 1,
        "job": "j1",
        "op": "fit",
        "family": "ano-anomalydino",
        "family_version": 1,
        "worker": str(Path(RUN_SCRIPT).parent / "anomalydino.py"),
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": {"resolution": 56, "k": 1, "foreground_mask": "off"},
        "component": {"model": "vit_small_patch14_dinov2", "weights": None},
        "inputs": {"images": items},
        "out_dir": "out",
        "test": {"random_weights": True},
    }
    (folder / "fit.json").write_text(json.dumps(spec), encoding="utf-8")
    python_args = [python, "-u", str(RUN_SCRIPT), str(folder / "fit.json")]
    done = subprocess.run(python_args, cwd=folder, capture_output=True, text=True, timeout=900, check=False)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    ids = json.loads((folder / "out" / "normal_ids.json").read_text(encoding="utf-8"))
    return dict(zip(ids, np.load(folder / "out" / "normal_scores.npy").tolist(), strict=True))


@pytest.mark.ml
def test_the_real_worker_leaves_out_the_whole_part(tmp_path):
    python = os.environ.get("CONTINUOUS_LEARNING_ML_PYTHON") or sys.executable
    found = subprocess.run(
        [python, "-c", "import torch, timm"], capture_output=True, timeout=300, check=False
    )
    if found.returncode != 0:
        pytest.skip("the ML Python has no torch or timm")
    folders, items = {}, []
    for number in range(10):  # five parts, two views each: the second view is a copy of the first
        image_id, part = f"i{number}", f"p{number // 2}"
        path = tmp_path / f"{image_id}.png"
        pixels = np.random.default_rng(number // 2).integers(0, 255, (40, 40, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(path)
        folders[image_id] = part
        items.append({"id": image_id, "path": str(path)})
    groups, how = leave_out_groups([item["id"] for item in items], folders, {})
    assert how == BY_PART
    by_image = real_fit(python, tmp_path, [{**item, "group": item["id"]} for item in items])
    (tmp_path / "out").rename(tmp_path / "by_image")
    by_part = real_fit(python, tmp_path, [{**item, "group": groups[item["id"]]} for item in items])
    assert max(by_image.values()) < 1e-3  # its twin stayed in the bank: every view looks perfectly normal
    assert min(by_part.values()) > 10 * max(by_image.values(), default=0.0)
