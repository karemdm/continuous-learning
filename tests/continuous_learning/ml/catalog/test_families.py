import copy
import json
import shutil
from pathlib import Path

import pytest

import continuous_learning
from continuous_learning.core.errors_ml import (
    FamilyDeviceNotSupported,
    FamilyLicenceGate,
    FamilyNotFound,
    FamilyNotInstalled,
    FamilyParamOutOfRange,
    FamilyParamsInvalid,
    FamilyRequiresGpu,
    MlPythonUnavailable,
)
from continuous_learning.ml.catalog import families as families_module
from continuous_learning.ml.catalog.families import (
    FAMILIES_DIR,
    Families,
    availability,
    check_ready,
    families_to_reinstall,
    load_manifest,
    params_invalid,
    resolve_params,
    validate_manifest,
)
from continuous_learning.ml.catalog.manifest_checks import ManifestError
from continuous_learning.ml.envs.devices import Device, Probe

FAKE = FAMILIES_DIR / "fake-memory"
MANIFEST = json.loads((FAKE / "manifest.json").read_text(encoding="utf-8"))
CPU = Device("cpu", "cpu", "x86", None, 8)
GPU = Device("cuda:0", "cuda", "RTX", 8192, None)


def probe(*devices, modules=None, ok=True):
    found = {"numpy": "2.0"} if modules is None else modules
    return Probe(python="py", ok=ok, devices=devices or (CPU,), modules=found)


def changed(**fields):
    """Copy the fake manifest with fields changed; ``a__b`` is the path a.b, None deletes."""
    data = copy.deepcopy(MANIFEST)
    for path, value in fields.items():
        target = data
        keys = path.split("__")
        for key in keys[:-1]:
            target = target[key]
        if value is None:
            del target[keys[-1]]
        else:
            target[keys[-1]] = value
    return data


def test_the_fake_manifest_loads():
    family = load_manifest(FAKE)
    assert family.id == "fake-memory"
    assert family.functionality == "classification"
    assert family.worker.name == "fake.py" and family.worker.is_file()
    assert family.name["pt"] and family.name["en"]
    assert family.params["properties"]["dim"]["default"] == 16


@pytest.mark.parametrize(
    ("fields", "field"),
    [
        ({"manifest_version": 2}, "manifest_version"),
        ({"id": "Fake-Memory"}, "id"),
        ({"id": "det-memory-x"}, "id"),
        ({"functionality": "poetry"}, "functionality"),
        ({"family_version": 0}, "family_version"),
        ({"family_version": True}, "family_version"),
        ({"approach": "magic"}, "approach"),
        ({"name": {"pt": "x"}}, "name"),
        ({"licence__kind": "copyleft"}, "licence.kind"),
        ({"licence__kind": "whatever"}, "licence.kind"),
        ({"licence__gated": "no"}, "licence.gated"),
        ({"licence": None}, "licence"),
        ({"devices": {"cpu": "good"}}, "devices"),
        ({"devices__cpu": "fast"}, "devices"),
        ({"needs__data": ["poems"]}, "needs.data"),
        ({"requires": [""]}, "requires"),
        ({"produces": ["poems"]}, "produces"),
        ({"operations__train": {"where": "worker", "lane": "device"}}, "operations"),
        ({"operations__embed__where": "cloud"}, "operations.embed.where"),
        ({"operations__embed": "x"}, "operations.embed"),
        ({"artefact": "zip"}, "artefact"),
        ({"variants": []}, "variants"),
        ({"variants": ["x"]}, "variants.0"),
        ({"variants": [{"id": "a", "label": "A"}, {"id": "a", "label": "B"}]}, "variants.1.id"),
        ({"variants": [{"id": "a", "label": "A", "default_for": ["tpu"]}]}, "variants.0.default_for"),
        ({"maturity": "beta"}, "maturity"),
        ({"group": "vit"}, "group"),
        ({"recommended_for": "cpu"}, "recommended_for"),
        ({"recommended_for": ["tpu"]}, "recommended_for"),
        ({"recommended_for": ["cpu"], "licence__research_only": True}, "recommended_for"),
        ({"produces": ["region_probs"]}, "provides_scores"),
        ({"produces": ["region_probs"], "provides_scores": "yes"}, "provides_scores"),
        ({"provides_scores": True}, "provides_scores"),
        ({"worker": "../../../errors.py"}, "worker"),
        ({"worker": "missing.py"}, "worker"),
        ({"worker": 3}, "worker"),
        ({"params": {"type": "array"}}, "params"),
        ({"params__properties": []}, "params.properties"),
        ({"params__properties__dim": 3}, "params.dim"),
        ({"params__properties__dim__pattern": "x"}, "params.dim"),
        ({"params__properties__dim__type": "array"}, "params.dim.type"),
        ({"params__properties__dim__enum": []}, "params.dim.enum"),
        ({"params__properties__dim__minimum": "2"}, "params.dim.minimum"),
        ({"params__properties__dim__default": 1}, "params.dim.default"),
        ({"params__properties__dim__default": None}, "params.dim.default"),
        ({"params__properties__dim__x-default-by-device": {"tpu": 4}}, "params.dim.x-default-by-device.tpu"),
        ({"params__properties__dim__x-default-by-device": 4}, "params.dim.x-default-by-device"),
        ({"params__properties__dim__x-label": "Vector"}, "params.dim.x-label"),
        ({"params__properties__delay_ms__x-help": {"en": "only en"}}, "params.delay_ms.x-help"),
        ({"params__properties__dim__x-fingerprint": "both"}, "params.dim.x-fingerprint"),
        ({"params__properties__dim__x-advanced": "yes"}, "params.dim.x-advanced"),
    ],
)
def test_manifests_that_break_the_contract_are_refused(fields, field):
    with pytest.raises(ManifestError) as caught:
        validate_manifest(changed(**fields), FAKE)
    assert caught.value.field == field


@pytest.mark.parametrize(("prefix", "output"), [("ins", "instance_masks"), ("sem", "region_probs")])
def test_a_segmentation_family_is_ins_or_sem_and_declares_its_output(tmp_path, monkeypatch, prefix, output):
    folder = tmp_path / f"{prefix}-memory-x"
    shutil.copytree(FAKE, folder)
    (folder / "worker.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(families_module, "ML_DIR", tmp_path)
    scores = {"provides_scores": True} if output == "region_probs" else {}
    data = changed(
        id=folder.name, functionality="segmentation", produces=[output], worker="worker.py", **scores
    )
    assert validate_manifest(data, folder).produces == (output,)
    with pytest.raises(ManifestError) as caught:
        validate_manifest(changed(id=folder.name, functionality="segmentation", produces=["boxes"]), folder)
    assert caught.value.field == "produces"
    with pytest.raises(ManifestError) as wrong:
        validate_manifest(changed(id=folder.name, functionality="detection", produces=[output]), folder)
    assert wrong.value.field == "id" and "<det>" in str(wrong.value)


def test_a_manifest_must_be_an_object_and_match_its_folder(tmp_path):
    with pytest.raises(ManifestError):
        validate_manifest([], FAKE)
    with pytest.raises(ManifestError, match="folder"):
        validate_manifest(MANIFEST, tmp_path / "other-name")


def test_a_damaged_manifest_is_listed_not_offered(tmp_path):
    shutil.copytree(FAKE, tmp_path / "fake-memory")
    broken = tmp_path / "fake-broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "_private").mkdir()
    catalogue = Families(roots=(tmp_path,))
    assert list(catalogue.families) == []  # the copied fake points at a worker outside the ML folder
    assert {item.id: item.field for item in catalogue.damaged} == {
        "fake-broken": "manifest",
        "fake-memory": "worker",
    }


def test_a_family_id_seen_twice_is_damaged():
    catalogue = Families(roots=(FAMILIES_DIR, FAMILIES_DIR))
    in_tree = [folder for folder in FAMILIES_DIR.iterdir() if (folder / "manifest.json").is_file()]
    assert [item.reason for item in catalogue.damaged] == ["repeats another family"] * len(in_tree)


def test_list_get_and_requires():
    catalogue = Families()
    assert [family.id for family in catalogue.select("classification")] == [
        "cls-finetune-dinov2",
        "cls-finetune-timm",
        "cls-memory-bioclip2",
        "cls-memory-dinov2",
        "cls-memory-dinov3",
        "cls-memory-pe",
        "cls-memory-siglip2",
        "cls-memory-timm",
        "cls-memory-tips",
        "fake-memory",
    ]
    finetune = catalogue.get("cls-finetune-timm")
    assert (finetune.approach, finetune.artefact, finetune.devices["cpu"]) == ("finetune", "weights", "slow")
    assert [item["component_variant"] for item in finetune.variants] == ["efficientnet:b0", "dinov2:vits14"]
    assert [family.id for family in catalogue.select("detection")] == [
        "det-derived-regions",
        "det-finetune-deimv2",
        "det-finetune-dfine",
        "det-finetune-rfdetr",
        "det-matching-ntt",
        "det-matching-owlv2",
        "fake-detect",
    ]
    assert [family.id for family in catalogue.select("segmentation")] == [
        "fake-instance",
        "fake-semantic",
        "ins-derived-boxsam",
        "ins-finetune-maskrcnn",
        "ins-finetune-rfdetr",
        "ins-matching-ntt",
        "sem-finetune-segformer",
        "sem-finetune-unet",
        "sem-matching-frost",
        "sem-matching-gfsam",
        "sem-matching-insid3",
        "sem-matching-matcher",
        "sem-matching-patchknn",
        "sem-matching-sansa",
        "sem-matching-seggpt",
        "sem-memory-dense",
    ]
    assert catalogue.get("fake-memory").id == "fake-memory"
    with pytest.raises(FamilyNotFound):
        catalogue.get("cls-memory-nothing")
    assert catalogue.requires() == [
        "mobile_sam",
        "numpy",
        "open_clip",
        "safetensors",
        "sam2",
        "scipy",
        "segment_anything_hq",
        "segmentation_models_pytorch",
        "timm",
        "torch",
        "torchvision",
        "transformers",
    ]


def test_resolve_params_fills_defaults_per_device():
    family = validate_manifest(changed(**{"params__properties__dim__x-default-by-device": {"cpu": 8}}), FAKE)
    assert resolve_params(family, {}, "cpu") == {"dim": 8, "delay_ms": 0}
    assert resolve_params(family, {}, "cuda") == {"dim": 16, "delay_ms": 0}
    assert resolve_params(family, {"dim": 32}, "cpu")["dim"] == 32


@pytest.mark.parametrize("values", [{"dim": "8"}, {"dim": True}, {"size": 3}])
def test_resolve_params_refuses_bad_values(values):
    with pytest.raises(FamilyParamsInvalid):
        resolve_params(load_manifest(FAKE), values, "cpu")


@pytest.mark.parametrize("value", [1, 5000])
def test_a_number_out_of_range_is_refused_with_the_range(value):
    family = load_manifest(FAKE)
    spec = family.params["properties"]["dim"]
    with pytest.raises(FamilyParamOutOfRange) as caught:
        resolve_params(family, {"dim": value}, "cpu")
    assert caught.value.code == "family_param_out_of_range"
    bounds = caught.value.params["minimum"], caught.value.params["maximum"]
    assert bounds == (spec["minimum"], spec["maximum"])


def test_a_refused_parameter_names_the_family_and_the_parameter_as_the_interface_does():
    label = {"pt": "Passos", "en": "Steps"}
    family = validate_manifest(changed(**{"params__properties__dim__x-label": label}), FAKE)
    assert params_invalid(family, "dim").params == {
        "family": family.id,
        "field": "dim",
        "family_name": family.name,
        "field_name": label,
    }
    assert params_invalid(family, "variant").params["field_name"] == {"pt": "Tamanho", "en": "Size"}
    assert params_invalid(family, "nope").params["field_name"] == "nope"


def test_enum_parameters():
    label = {"pt": "a", "en": "b"}
    data = changed(
        params__properties__dim={"type": "integer", "enum": [8, 16], "default": 8, "x-label": label}
    )
    family = validate_manifest(data, FAKE)
    assert resolve_params(family, {"dim": 16}, "cpu")["dim"] == 16
    with pytest.raises(FamilyParamsInvalid):
        resolve_params(family, {"dim": 12}, "cpu")


MATCHING = ["det-matching-ntt", "det-matching-owlv2"]


def matching_family(family_id):
    return load_manifest(Path(continuous_learning.__file__).parent / "ml" / "families" / family_id)


@pytest.mark.parametrize("family_id", MATCHING)
@pytest.mark.parametrize(("name", "value"), [("score_threshold", 0.25), ("nms_iou", 0.45)])
def test_a_threshold_takes_any_number_in_range_or_stays_empty(family_id, name, value):
    family = matching_family(family_id)
    assert resolve_params(family, {}, "cpu")[name] is None
    assert resolve_params(family, {name: value}, "cpu")[name] == value


@pytest.mark.parametrize("family_id", MATCHING)
@pytest.mark.parametrize(
    ("name", "value", "kept"), [("score_threshold", "auto", None), ("nms_iou", "0.5", 0.5)]
)
def test_a_threshold_saved_as_text_by_an_older_run_still_reads(family_id, name, value, kept):
    assert resolve_params(matching_family(family_id), {name: value}, "cpu")[name] == kept


@pytest.mark.parametrize("family_id", MATCHING)
@pytest.mark.parametrize(
    ("name", "value"), [("score_threshold", 0.05), ("score_threshold", 0.95), ("nms_iou", 0.2)]
)
def test_a_threshold_out_of_range_is_refused_with_the_range(family_id, name, value):
    with pytest.raises(FamilyParamOutOfRange):
        resolve_params(matching_family(family_id), {name: value}, "cpu")


def test_the_options_of_images_with_no_right_side_up_say_what_they_do():
    folder = Path(continuous_learning.__file__).parent / "ml" / "families"
    for manifest in sorted(folder.glob("cls-memory-*/manifest.json")):
        props = json.loads(manifest.read_text(encoding="utf-8"))["params"]["properties"]
        assert props["no_orientation"]["x-label"]["en"].startswith("Images with no right side up"), manifest
        assert "embedding" in props["no_orientation"]["x-help"]["pt"], manifest
        labels = props["symmetries"]["x-enum-labels"]
        assert labels["4"]["en"] == "4: the 4 rotations" and "mirror" in labels["8"]["en"], manifest


def test_availability_statuses():
    family = load_manifest(FAKE)
    found = availability(family, probe(GPU, CPU))
    assert (found.status, found.devices, found.recommended_device) == (
        "installed",
        ("cuda:0", "cpu"),
        "cuda:0",
    )
    assert availability(family, probe(modules={})).status == "needs_extra"
    assert availability(family, probe(modules={})).missing == ("numpy",)
    gpu_only = validate_manifest(changed(devices={"cuda": "good", "mps": "no", "cpu": "no"}), FAKE)
    assert availability(gpu_only, probe(CPU)).status == "not_available"
    assert availability(gpu_only, probe(CPU)).recommended_device is None
    slow_cpu = validate_manifest(changed(devices={"cuda": "no", "mps": "no", "cpu": "slow"}), FAKE)
    assert availability(slow_cpu, probe(GPU, CPU)).recommended_device == "cpu"
    gated = validate_manifest(changed(licence__gated=True), FAKE)
    assert availability(gated, probe()).status == "licence_gate"


def test_check_ready():
    family = load_manifest(FAKE)
    check_ready(family, probe(), "cpu")
    with pytest.raises(MlPythonUnavailable):
        check_ready(family, probe(ok=False), "cpu")
    with pytest.raises(FamilyNotInstalled) as caught:
        check_ready(family, probe(modules={}), "cpu")
    assert caught.value.params["missing"] == "numpy"
    gpu_only = validate_manifest(changed(devices={"cuda": "good", "mps": "no", "cpu": "no"}), FAKE)
    with pytest.raises(FamilyDeviceNotSupported):
        check_ready(gpu_only, probe(GPU, CPU), "cpu")
    with pytest.raises(FamilyRequiresGpu):
        check_ready(gpu_only, probe(CPU), "cpu")
    with pytest.raises(FamilyLicenceGate):
        check_ready(validate_manifest(changed(licence__gated=True), FAKE), probe(), "cpu")


def test_the_families_folder_is_inside_the_package():
    assert families_module.ML_DIR == Path(continuous_learning.__file__).resolve().parent / "ml"


def test_the_memory_family_runs_its_head_in_the_core_and_its_backbone_in_a_worker():
    family = load_manifest(FAMILIES_DIR / "cls-memory-dinov2")
    assert (family.functionality, family.approach, family.artefact) == ("classification", "memory", "head")
    assert family.components == ("dinov2",) and family.requires == ("torch", "timm")
    assert family.operations["embed"] == {"where": "worker", "lane": "device"}
    for operation in ("fit", "predict"):
        assert family.operations[operation] == {"where": "core", "lane": "light"} | (
            {"head": "auto"} if operation == "fit" else {}
        )
    assert [item["id"] for item in family.variants] == ["vits14", "vitb14"]
    assert resolve_params(family, {}, "cpu") == {"head": "auto", "no_orientation": False, "symmetries": 4}
    assert resolve_params(family, {"no_orientation": True, "symmetries": 8}, "cpu")["symmetries"] == 8


def test_the_patchcore_family_keeps_a_coreset_bank_of_normal_patches_in_a_worker():
    family = load_manifest(FAMILIES_DIR / "ano-patchcore")
    assert (family.functionality, family.approach, family.artefact) == ("anomaly", "normal_only", "bank")
    assert family.components == ("wideresnet",) and family.group == "cnn" and family.recommended_for == ()
    assert family.operations["fit"] == family.operations["predict"] == {"where": "worker", "lane": "device"}
    assert [item["id"] for item in family.variants] == ["wrn50"]
    assert resolve_params(family, {}, "cpu") == {"resolution": 256, "coreset_ratio": 0.1}
    assert resolve_params(family, {"coreset_ratio": 0.5}, "cuda")["coreset_ratio"] == 0.5
    assert family.worker.name == "patchcore.py"


def test_the_padim_family_keeps_a_gaussian_per_position_in_a_worker():
    family = load_manifest(FAMILIES_DIR / "ano-padim")
    assert (family.functionality, family.approach, family.artefact) == ("anomaly", "normal_only", "bank")
    assert family.components == ("resnet", "wideresnet") and family.group == "cnn"
    assert [(item["id"], item["component_variant"]) for item in family.variants] == [
        ("resnet18", "resnet:r18"),
        ("wrn50", "wideresnet:wrn50"),
    ]
    assert family.operations["fit"] == family.operations["predict"] == {"where": "worker", "lane": "device"}
    assert resolve_params(family, {}, "cpu") == {"resolution": 256, "features": 100}
    assert family.worker.name == "padim.py"


def test_the_efficientad_family_trains_a_student_against_its_teacher_and_downloads_the_penalty_images():
    family = load_manifest(FAMILIES_DIR / "ano-efficientad")
    assert (family.functionality, family.approach, family.artefact) == ("anomaly", "normal_only", "bank")
    assert family.components == ("efficientad", "imagenette") and family.devices["cpu"] == "slow"
    assert family.needs["min_per_class"] == 10 and family.recommended_for == ()
    assert [(item["id"], item["component_variant"]) for item in family.variants] == [
        ("small", "efficientad:small"),
        ("medium", "efficientad:medium"),
    ]
    assert all(item["extra_components"] == ["imagenette:160"] for item in family.variants)
    assert resolve_params(family, {}, "cpu") == {"steps": 200}  # minutes on the processor, not hours
    assert resolve_params(family, {}, "cuda") == {"steps": 2000}
    assert family.worker.name == "efficientad.py"


def test_the_efficientad_family_is_research_only_because_of_the_imagenet_penalty_images():
    family = load_manifest(FAMILIES_DIR / "ano-efficientad")
    assert family.licence["research_only"] is True and family.licence["kind"] == "research_only"
    assert family.research_terms() == "https://www.image-net.org/download"


def test_the_winclip_family_works_from_prompts_and_needs_no_normal_image():
    family = load_manifest(FAMILIES_DIR / "ano-winclip")
    assert (family.functionality, family.approach, family.artefact) == ("anomaly", "normal_only", "bank")
    assert family.components == ("openclip",) and family.group == "clip" and family.extra == "openclip"
    assert family.needs["min_per_class"] == 0 and family.needs["uses_normal_class"] is True
    assert family.maturity == "experimental" and family.worker.name == "winclip.py"
    assert resolve_params(family, {}, "cpu") == {"object_name": "object", "shots": 4}
    assert resolve_params(family, {"shots": 0}, "cuda")["shots"] == 0


def test_the_dinomaly_family_trains_a_decoder_on_a_dinov2_with_registers():
    family = load_manifest(FAMILIES_DIR / "ano-dinomaly")
    assert (family.functionality, family.approach, family.artefact) == ("anomaly", "normal_only", "bank")
    assert (
        family.components == ("dinov2reg",) and family.group == "dino" and family.maturity == "experimental"
    )
    assert family.devices["cpu"] == "slow" and family.needs["min_per_class"] == 10
    assert [(item["id"], item["component_variant"]) for item in family.variants] == [
        ("vits14", "dinov2reg:vits14"),
        ("vitb14", "dinov2reg:vitb14"),
    ]
    assert resolve_params(family, {}, "cpu") == {"resolution": 224, "steps": 1500}
    assert family.worker.name == "dinomaly.py"


def test_the_musc_family_scores_a_pool_with_no_label_and_is_mit():
    family = load_manifest(FAMILIES_DIR / "ano-musc")
    assert (family.functionality, family.approach, family.artefact) == ("anomaly", "normal_only", "bank")
    assert family.components == ("dinov2",) and family.maturity == "experimental" and family.group == "dino"
    assert family.needs["min_per_class"] == 0 and family.devices["cpu"] == "slow"
    assert family.licence["kind"] == "permissive" and family.licence["code"] == "MIT"
    assert [item["id"] for item in family.variants] == ["vits14", "vitb14"]
    assert resolve_params(family, {}, "cpu") == {"resolution": 224, "closest_share": 0.1}
    assert family.worker.name == "musc.py"


def test_the_global_embedding_family_scores_whole_images_with_dinov3_on_any_device():
    family = load_manifest(FAMILIES_DIR / "ano-embedding")
    assert (family.functionality, family.approach, family.artefact) == ("anomaly", "normal_only", "bank")
    assert family.components == ("dinov3",) and family.maturity == "experimental" and family.group == "dino"
    assert family.devices["cpu"] == "good" and family.needs["min_per_class"] == 1
    assert family.licence["kind"] == "custom" and family.licence["gated"] is False
    assert [item["id"] for item in family.variants] == ["vits16"]
    assert resolve_params(family, {}, "cpu") == {"resolution": 224, "k": 1}
    assert family.worker.name == "globalembedding.py"


def test_the_dinov2_fine_tuning_family_trains_vitb14_with_lora_by_default():
    timm = load_manifest(FAMILIES_DIR / "cls-finetune-timm")
    family = load_manifest(FAMILIES_DIR / "cls-finetune-dinov2")
    assert (family.approach, family.artefact, family.worker) == ("finetune", "weights", timm.worker)
    assert family.operations == timm.operations and family.components == ("dinov2",)
    assert [(item["id"], item["component_variant"]) for item in family.variants] == [
        ("vitb14", "dinov2:vitb14")
    ]
    assert [item["label"] for item in family.variants] == ["ViT-B/14"]  # the name of the family says DINOv2
    cpu = resolve_params(family, {}, "cpu")
    assert (cpu["method"], cpu["lora_rank"], cpu["epochs"], cpu["batch_size"]) == ("lora", 8, 8, 8)
    assert resolve_params(family, {"method": "last_blocks"}, "cuda")["epochs"] == 30
    assert set(family.params["properties"]) == set(timm.params["properties"]) | {"method", "lora_rank"}


def test_the_timm_memory_family_has_one_backbone_per_variant():
    dinov2 = load_manifest(FAMILIES_DIR / "cls-memory-dinov2")
    family = load_manifest(FAMILIES_DIR / "cls-memory-timm")
    assert (family.functionality, family.approach, family.artefact) == ("classification", "memory", "head")
    assert family.components == ("convnext", "efficientnet") and family.licence["weights"] == "Apache-2.0"
    assert family.operations == dinov2.operations and family.params == dinov2.params
    assert family.devices["cpu"] == "good" and family.worker == dinov2.worker
    assert [(item["id"], item["component_variant"]) for item in family.variants] == [
        ("convnext-t", "convnext:tiny"),
        ("efficientnet-b0", "efficientnet:b0"),
    ]


def test_the_siglip2_memory_family_shares_the_memory_loop_with_its_own_backbone():
    dinov2 = load_manifest(FAMILIES_DIR / "cls-memory-dinov2")
    family = load_manifest(FAMILIES_DIR / "cls-memory-siglip2")
    assert (family.functionality, family.approach, family.artefact) == ("classification", "memory", "head")
    assert family.components == ("siglip2",) and family.licence["weights"] == "Apache-2.0"
    assert family.operations == dinov2.operations and family.params == dinov2.params
    assert [(item["id"], item["component_variant"]) for item in family.variants] == [
        ("vitb16", "siglip2:vitb16")
    ]
    assert family.worker == dinov2.worker


def test_the_dinov3_memory_family_records_its_custom_licence_and_is_never_recommended():
    dinov2 = load_manifest(FAMILIES_DIR / "cls-memory-dinov2")
    family = load_manifest(FAMILIES_DIR / "cls-memory-dinov3")
    assert (family.functionality, family.approach, family.artefact) == ("classification", "memory", "head")
    assert family.components == ("dinov3",) and family.licence["weights"] == "dinov3-license"
    assert family.licence["kind"] == "custom" and family.licence["gated"] is False
    assert family.operations == dinov2.operations and family.params == dinov2.params
    assert [item["id"] for item in family.variants] == ["vits16"] and family.worker == dinov2.worker


def test_the_pe_memory_family_is_a_ladder_of_fixed_size_towers_on_the_shared_memory_loop():
    dinov2 = load_manifest(FAMILIES_DIR / "cls-memory-dinov2")
    family = load_manifest(FAMILIES_DIR / "cls-memory-pe")
    assert (family.functionality, family.approach, family.artefact) == ("classification", "memory", "head")
    assert family.components == ("pe",) and family.licence["weights"] == "Apache-2.0"
    assert family.operations == dinov2.operations and family.params == dinov2.params
    assert [(item["id"], item["component_variant"]) for item in family.variants] == [
        ("vit-t384", "pe:vit-t384"),
        ("vit-s384", "pe:vit-s384"),
        ("vit-b224", "pe:vit-b224"),
        ("vit-l336", "pe:vit-l336"),
    ]
    assert [item["id"] for item in family.variants if "cpu" in item["default_for"]] == ["vit-s384"]
    assert family.worker == dinov2.worker


def test_the_bioclip_memory_family_is_experimental_never_recommended_and_needs_open_clip():
    dinov2 = load_manifest(FAMILIES_DIR / "cls-memory-dinov2")
    family = load_manifest(FAMILIES_DIR / "cls-memory-bioclip2")
    assert (family.functionality, family.approach, family.artefact) == ("classification", "memory", "head")
    assert family.components == ("bioclip",) and family.licence["weights"] == "MIT"
    assert family.maturity == "experimental" and family.recommended_for == ()
    assert "open_clip" in family.requires
    assert family.operations == dinov2.operations and family.params == dinov2.params
    assert [(item["id"], item["component_variant"]) for item in family.variants] == [
        ("bioclip-vitb16", "bioclip:bioclip-vitb16"),
        ("bioclip2-vitl14", "bioclip:bioclip2-vitl14"),
    ]
    assert family.worker == dinov2.worker


def test_the_tips_memory_family_is_experimental_and_never_recommended():
    dinov2 = load_manifest(FAMILIES_DIR / "cls-memory-dinov2")
    family = load_manifest(FAMILIES_DIR / "cls-memory-tips")
    assert (family.functionality, family.approach, family.artefact) == ("classification", "memory", "head")
    assert family.components == ("tips",) and family.licence["weights"] == "Apache-2.0"
    assert family.maturity == "experimental" and family.recommended_for == ()
    assert family.operations == dinov2.operations and family.params == dinov2.params
    assert [(item["id"], item["component_variant"]) for item in family.variants] == [
        ("tipsv1-s14", "tips:tipsv1-s14"),
        ("tipsv2-b14", "tips:tipsv2-b14"),
        ("tipsv2-l14", "tips:tipsv2-l14"),
    ]
    assert family.worker == dinov2.worker


def test_a_family_without_a_group_is_other_and_recommended_on_no_device():
    family = validate_manifest(changed(group=None), FAKE)
    assert (family.group, family.recommended_for) == ("other", ())
    named = validate_manifest(changed(group="dino", recommended_for=["cpu", "cuda"]), FAKE)
    assert (named.group, named.recommended_for) == ("dino", ("cpu", "cuda"))


def test_a_region_family_declares_whether_its_probabilities_are_scores():
    assert validate_manifest(changed(), FAKE).provides_scores is False
    assert validate_manifest(changed(provides_scores=False), FAKE).provides_scores is False
    soft = validate_manifest(changed(produces=["region_probs"], provides_scores=True), FAKE)
    hard = validate_manifest(changed(produces=["region_probs"], provides_scores=False), FAKE)
    assert (soft.provides_scores, hard.provides_scores) == (True, False)


def test_the_families_to_reinstall_are_those_that_lost_their_extra():
    cpu = Device("cpu", "cpu", "x86", None, 8)
    lost_timm = Probe(
        python="p", ok=True, devices=(cpu,), modules={"torch": "2.5", "timm": None, "sam2": "1"}
    )
    found = families_to_reinstall(Families(), lost_timm)
    assert {"cls-finetune-timm", "cls-memory-timm"} <= found
    assert "det-matching-ntt" in found and "fake-memory" not in found  # it needs timm too
    assert families_to_reinstall(Families(), Probe(python="p", ok=False)) == frozenset()


def test_the_text_choices_of_a_family_have_a_name_in_both_languages():
    # a choice such as "lora" or "knn" is shown with its name, never as the id the code uses
    for manifest in sorted(FAMILIES_DIR.glob("*/manifest.json")):
        properties = json.loads(manifest.read_text(encoding="utf-8"))["params"]["properties"]
        for name in ("method", "head", "augmentation"):
            spec = properties.get(name)
            if spec is None or not all(isinstance(item, str) for item in spec["enum"]):
                continue
            labels = spec.get("x-enum-labels", {})
            for option in spec["enum"]:
                assert set(labels.get(option, {})) == {"pt", "en"}, (manifest.parent.name, name, option)
            assert spec["x-label"]["en"] != "Head", manifest.parent.name
