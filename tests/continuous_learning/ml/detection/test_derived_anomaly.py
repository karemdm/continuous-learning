"""The spec of the anomaly version a derived family follows (no worker is run, no weights are downloaded)."""

from pathlib import Path
from types import SimpleNamespace

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.detection import derived_anomaly
from continuous_learning.ml.detection.derived import Source


def source(family_id="ano-anomalydino", variant_id="vits14", component="dinov2", inner="vits14"):
    family = Families().get(family_id)
    variant = next(item for item in family.variants if item["id"] == variant_id)
    found = Components().get(component)
    return Source(
        1,
        {},
        family,
        variant,
        {"resolution": 224},
        ["abnormal"],
        {"c001": "abnormal"},
        ((found, found.variant(inner)),),
        Path("models") / "m1" / "bank.npz",
        "anomaly",
        (0.1, 0.5),
    )


def context():
    return SimpleNamespace(job_id="j1", progress=lambda *_: None, cancelled=lambda: False)


def test_the_spec_runs_the_predict_of_the_anomaly_family_on_the_bank_of_the_version(monkeypatch, tmp_path):
    cached = tmp_path / "weights.safetensors"
    monkeypatch.setattr(derived_anomaly, "ensure_weights", lambda *_: cached)
    found = derived_anomaly.anomaly_source_inputs(tmp_path, source(), "cpu", context())
    spec = found["source"]
    assert spec["op"] == "predict" and spec["family"] == "ano-anomalydino" and spec["device"] == "cpu"
    assert spec["inputs"] == {"bank": str(Path("models") / "m1" / "bank.npz")}
    assert spec["params"] == {"resolution": 224}
    component = spec["component"]
    assert component["id"] == "dinov2" and component["variant"] == "vits14"
    assert component["weights"] == str(cached) and "extras" not in component
    assert component["model"] == "vit_small_patch14_dinov2.lvd142m" and len(component["mean"]) == 3
    assert found["class_map"] == {"c001": "abnormal"}
    assert found["anomaly"] == {"median": 0.1, "threshold": 0.5}


def test_the_extra_files_of_the_variant_are_given_to_the_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(
        derived_anomaly, "ensure_weights", lambda _root, component, *_: tmp_path / component.id
    )
    follows = source("ano-efficientad", "small", "efficientad", "small")
    penalty = Components().get("imagenette")
    follows = Source(
        *[getattr(follows, name) for name in ("number", "card", "family", "variant", "params", "classes")],
        follows.class_map,
        (*follows.parts, (penalty, penalty.variant("160"))),
        follows.weights,
        follows.kind,
        follows.scale,
    )
    component = derived_anomaly.anomaly_source_inputs(tmp_path, follows, "cuda", context())["source"][
        "component"
    ]
    assert component["id"] == "efficientad" and component["extras"] == {
        "imagenette": str(tmp_path / "imagenette")
    }


def test_a_family_with_no_backbone_has_an_empty_component(monkeypatch, tmp_path):
    monkeypatch.setattr(derived_anomaly, "ensure_weights", lambda *_: None)
    bare = source()
    bare = Source(
        *[getattr(bare, name) for name in ("number", "card", "family", "variant", "params", "classes")],
        bare.class_map,
        (),
        bare.weights,
        bare.kind,
        bare.scale,
    )
    assert (
        derived_anomaly.anomaly_source_inputs(tmp_path, bare, "cpu", context())["source"]["component"] == {}
    )
