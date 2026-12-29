import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.learn_cmd import learn_text, start_learn, start_measure, with_left_out
from continuous_learning.cli_api.transport import ApiError
from continuous_learning.core.errors_ml import EpochsNeedFinetune, FamilyNotOfType, FamilyNotTrainable
from continuous_learning.core.errors_projects import TypeChoiceNeeded, TypeNotInProject

FAMILIES = {
    "classification": [
        {"id": "cls-memory-dinov2", "approach": "memory"},
        {"id": "cls-memory-siglip2", "approach": "memory"},
        {"id": "cls-finetune-timm", "approach": "finetune"},
    ],
    "anomaly": [
        {"id": "ano-anomalydino", "approach": "normal_only"},
        {"id": "ano-patchcore", "approach": "normal_only"},
    ],
    "detection": [
        {"id": "det-finetune-dfine", "approach": "finetune"},
        {"id": "fake-detect", "approach": "none"},
    ],
    "segmentation": [],
}


def test_help_names_the_options(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["learn", "--help"])
    assert "--help" in capsys.readouterr().out


class FakeTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        if path == "/api/projects/p0001":
            return {"types": ["classification", "detection", "segmentation", "anomaly"]}
        if method == "GET":
            return {"families": FAMILIES[path.rpartition("=")[2]]}
        self.calls.append((method, path, body))
        return {"id": "j1", "state": "queued"}


def run_learn(*options):
    args = build_parser().parse_args(["learn", "--project", "p0001", "--no-wait", *options])
    transport = FakeTransport()
    start_learn(transport, args)
    return transport.calls[0]


def test_classification_learns_through_learn():
    method, path, body = run_learn("--download")
    assert (method, path) == ("POST", "/api/projects/p0001/types/classification/learn")
    assert body == {"consent": True}


def test_detection_trains_the_default_family_of_the_server_by_default():
    _, path, body = run_learn("--type", "detection", "--device", "cpu")
    assert path == "/api/projects/p0001/types/detection/train"
    assert "family" not in body and "variant" not in body  # the server picks its default trainer
    assert body["device"] == "cpu"
    _, _, body = run_learn("--type", "detection", "--variant", "small-vitb14")
    assert "family" not in body and body["variant"] == "small-vitb14"


def test_segmentation_trains_and_a_chosen_family_overrides():
    _, path, body = run_learn("--type", "segmentation")
    assert path.endswith("/segmentation/train") and "family" not in body
    _, _, body = run_learn("--type", "detection", "--family", "det-finetune-dfine", "--variant", "n")
    assert body["family"] == "det-finetune-dfine" and body["variant"] == "n"


def test_a_fine_tuning_family_of_classification_trains_with_its_variant():
    _, path, body = run_learn("--family", "cls-finetune-timm", "--variant", "efficientnet-b0")
    assert path == "/api/projects/p0001/types/classification/train"
    assert body["family"] == "cls-finetune-timm" and body["variant"] == "efficientnet-b0"


def test_a_memory_family_of_classification_learns_with_it():
    _, path, body = run_learn("--family", "cls-memory-siglip2")
    assert path == "/api/projects/p0001/types/classification/learn"
    assert body == {"consent": False, "family": "cls-memory-siglip2"}
    _, _, body = run_learn("--variant", "base")
    assert body == {"consent": False, "variant": "base"}  # the default family with another variant


def test_an_anomaly_family_learns_with_it():
    _, path, body = run_learn("--type", "anomaly", "--family", "ano-patchcore")
    assert path.endswith("/anomaly/learn") and body["family"] == "ano-patchcore"


def test_a_family_that_is_not_of_the_type_is_refused_with_the_families_of_the_type():
    with pytest.raises(FamilyNotOfType) as raised:
        run_learn("--family", "det-finetune-dfine")
    assert raised.value.params["families"] == "cls-finetune-timm, cls-memory-dinov2, cls-memory-siglip2"
    assert "cls-finetune-timm" in raised.value.translate("en") and "família" in raised.value.translate("pt")


def test_again_asks_to_learn_even_when_nothing_changed_and_a_training_never_sends_it():
    assert run_learn("--again")[2] == {"consent": False, "again": True}
    assert "again" not in run_learn("--again", "--family", "cls-finetune-timm")[2]


def test_the_test_families_are_not_listed_nor_taken_unless_the_server_offers_them():
    with pytest.raises(FamilyNotOfType) as raised:
        run_learn("--type", "detection", "--family", "nope")
    assert raised.value.params["families"] == "det-finetune-dfine"
    with pytest.raises(FamilyNotOfType):
        run_learn("--type", "detection", "--family", "fake-detect")


def test_epochs_go_to_a_training_and_a_round_that_does_not_train_refuses_them():
    assert run_learn("--type", "detection", "--epochs", "3")[2]["params"] == {"epochs": 3}
    assert run_learn("--family", "cls-finetune-timm", "--epochs", "2")[2]["params"] == {"epochs": 2}
    with pytest.raises(EpochsNeedFinetune):
        run_learn("--epochs", "3")
    with pytest.raises(FamilyNotTrainable) as raised:
        run_learn("--family", "cls-memory-dinov2", "--epochs", "3")
    assert raised.value.params == {"family": "cls-memory-dinov2"}
    for bad in ("0", "x", "-1"):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["learn", "--project", "p0001", "--epochs", bad])


class ProjectTransport:
    def __init__(self, types):
        self.types = types
        self.posted = []

    def call(self, method, path, body=None):
        if method == "GET":
            return {"id": "p0001", "types": self.types}
        self.posted.append(path)
        return {"id": "j1", "state": "queued"}


def measured_path(types, *options):
    args = build_parser().parse_args(["measure", "--project", "p0001", "--model", "2", "--no-wait", *options])
    transport = ProjectTransport(types)
    start_measure(transport, args)
    return transport.posted[0].split("/")[5]


def test_measure_works_on_the_one_type_of_boxes_or_shapes_of_the_project():
    # a classification project was told it has no detection type
    assert measured_path(["classification", "segmentation"]) == "segmentation"
    assert measured_path(["classification"]) == "classification"  # the API says measure does not apply to it
    assert measured_path(["detection", "segmentation"], "--type", "detection") == "detection"
    with pytest.raises(TypeChoiceNeeded) as raised:
        measured_path(["detection", "segmentation"])
    assert raised.value.params == {"available": "detection, segmentation"}


def test_a_type_the_project_lacks_is_refused_with_the_types_it_has():
    with pytest.raises(TypeNotInProject) as raised:
        run_learn("--type", "other")
    assert "classification, detection, segmentation, anomaly" in raised.value.translate("en")


class CardTransport:
    def __init__(self, left_out, refuse=False):
        self.left_out = left_out
        self.refuse = refuse

    def call(self, method, path, body=None):
        if self.refuse:
            raise ApiError(404, "model_not_found", "gone")
        if path.endswith("/classes"):
            return {"classes": [{"id": "c001", "name": "Bolt"}]}
        return {"number": 3, "support": {"left_out": self.left_out}}


def test_a_learn_round_names_the_classes_its_version_left_out():
    done = {"id": "j1", "kind": "ml_train", "state": "done", "result": {"model": 3}}
    base = "/api/projects/p0001/types/detection"
    job = with_left_out(CardTransport({"c001": 12, "c009": 4}), base, done)
    assert job["left_out"] == {"Bolt": 12, "c009": 4}  # a class gone since keeps its id
    assert learn_text(job).endswith("\nLeft out for too few examples: Bolt (12), c009 (4)")
    assert with_left_out(CardTransport({}), base, done) == done
    assert with_left_out(CardTransport({"c001": 1}, refuse=True), base, done) == done
    failed = {**done, "state": "failed", "result": None}
    assert with_left_out(CardTransport({"c001": 1}), base, failed) == failed
    assert "Left out" not in learn_text(done)
