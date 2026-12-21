import copy
import json

import pytest

from continuous_learning.core.errors_ml import ComponentNotFound, ComponentNotInstalled, MlPythonUnavailable
from continuous_learning.ml.catalog.component_types import ComponentError
from continuous_learning.ml.catalog.components import (
    COMPONENTS_DIR,
    Components,
    check_installed,
    extractor_description,
    extractor_fingerprint,
    load_component,
    validate_component,
)
from continuous_learning.ml.envs.devices import Device, Probe

DINOV2 = COMPONENTS_DIR / "dinov2.json"
SIGLIP2 = COMPONENTS_DIR / "siglip2.json"
SEGGPT = COMPONENTS_DIR / "seggpt.json"
BIOCLIP = COMPONENTS_DIR / "bioclip.json"
TIPS = COMPONENTS_DIR / "tips.json"
DINOV3 = COMPONENTS_DIR / "dinov3.json"
PE = COMPONENTS_DIR / "pe.json"
CONVNEXT = COMPONENTS_DIR / "convnext.json"
EFFICIENTNET = COMPONENTS_DIR / "efficientnet.json"
WIDERESNET = COMPONENTS_DIR / "wideresnet.json"
MASKRCNN = COMPONENTS_DIR / "maskrcnn.json"


def probe(modules, ok=True):
    return Probe(
        "py", ok, devices=(Device("cpu", "cpu", "CPU"),), modules=modules, error_params={"reason": "x"}
    )


def test_the_in_tree_dinov2_has_pinned_weights_and_defaults_per_device():
    component = load_component(DINOV2)
    assert component.id == "dinov2"
    assert component.default_variant("cpu").id == "vits14"
    assert component.default_variant("cuda").id == "vitb14"
    small = component.variant("vits14")
    assert small.model == "vit_small_patch14_dinov2.lvd142m"
    assert small.weights is not None and len(small.weights.revision) == 40 and len(small.weights.sha256) == 64
    assert small.weights.url("https://hub/").startswith(
        "https://hub/timm/vit_small_patch14_dinov2.lvd142m/resolve/"
    )
    assert component.size_of(None) == 224
    assert component.size_of(448) == 448
    with pytest.raises(ValueError):
        component.size_of(225)
    with pytest.raises(ComponentNotFound):
        component.variant("vitg14")


def test_the_in_tree_siglip2_is_one_pinned_base_tower_with_attention_pooling():
    component = load_component(SIGLIP2)
    assert component.id == "siglip2" and component.output["token"] == "map"
    assert component.near_duplicates is False and load_component(DINOV2).near_duplicates is True
    base = component.variant("vitb16")
    assert all(component.default_variant(kind) is base for kind in ("cpu", "mps", "cuda"))
    assert base.model == "vit_base_patch16_siglip_224.v2_webli" and base.dim == 768
    assert base.weights is not None and base.weights.licence == "Apache-2.0"
    assert base.weights.url("https://hub").startswith(
        "https://hub/timm/vit_base_patch16_siglip_224.v2_webli/resolve/"
    )
    assert component.preprocessing["mean"] == [0.5, 0.5, 0.5] and component.size_of(None) == 224
    with pytest.raises(ValueError):  # the checkpoint has a fixed input size
        component.size_of(448)


def test_the_in_tree_pe_is_a_ladder_of_pinned_towers_each_fixed_at_its_own_resolution():
    component = load_component(PE)
    assert component.id == "pe" and component.output["token"] == "map" and component.near_duplicates is False
    small = component.variant("vit-s384")
    assert all(component.default_variant(kind) is small for kind in ("cpu", "mps", "cuda"))
    assert small.model == "vit_pe_core_small_patch16_384.fb" and small.dim == 384
    assert component.preprocessing["mean"] == [0.5, 0.5, 0.5]
    for variant in component.variants:
        assert variant.weights is not None and variant.weights.licence == "Apache-2.0"
        assert len(variant.weights.revision) == 40 and len(variant.weights.sha256) == 64
        assert component.size_of(None, variant) == variant.config["size"]
    assert component.size_of(None) == 384 and component.size_of(224) == 224  # no variant: any listed size
    with pytest.raises(ValueError):  # the checkpoint of a variant has one input size
        component.size_of(224, small)
    assert component.size_of(224, component.variant("vit-b224")) == 224


def test_the_in_tree_bioclip_is_two_open_clip_towers_pinned_by_commit():
    component = load_component(BIOCLIP)
    assert component.id == "bioclip" and "open_clip" in component.requires
    assert component.near_duplicates is False and component.preprocessing["size"] == 224
    small, large = component.variant("bioclip-vitb16"), component.variant("bioclip2-vitl14")
    assert component.default_variant("cpu") is small and component.default_variant("cuda") is large
    for variant in (small, large):
        assert component.variant_config(variant)["loader"] == "open_clip"
        assert variant.weights is not None and variant.weights.licence == "MIT"
        assert len(variant.weights.revision) == 40 and len(variant.weights.sha256) == 64
    assert (small.dim, large.dim) == (512, 768)
    assert small.weights.file.endswith(".bin") and large.weights.file.endswith(".safetensors")


def test_the_in_tree_tips_is_three_vision_only_checkpoints_from_the_official_bucket():
    component = load_component(TIPS)
    assert (
        component.id == "tips" and component.output["token"] == "cls" and component.near_duplicates is False
    )
    assert component.preprocessing["mean"] == [0.0, 0.0, 0.0] and component.preprocessing["std"] == [
        1.0,
        1.0,
        1.0,
    ]
    assert component.size_of(None) == 448 and component.size_of(224) == 224
    small, large = component.variant("tipsv1-s14"), component.variant("tipsv2-l14")
    assert component.default_variant("cpu") is small and component.default_variant("cuda") is large
    assert [item.dim for item in component.variants] == [384, 768, 1024]
    for variant in component.variants:
        assert component.variant_config(variant)["loader"] == "tips"
        assert variant.weights is not None and variant.weights.licence == "Apache-2.0"
        assert variant.weights.url("https://hub").startswith("https://storage.googleapis.com/tips_data/")
        assert variant.weights.file.endswith("_vision.npz") and len(variant.weights.sha256) == 64


def test_the_in_tree_sam2_and_sansa_are_the_checkpoints_of_the_sansa_family():
    sam = Components().get("sam2")
    assert sam.kind == "segmenter" and sam.extra == "sam" and sam.worker.name == "sansa_regions.py"
    large = sam.variant("large")
    assert (
        large.model == "configs/sam2/sam2_hiera_l.yaml" and large.weights.repo == "facebook/sam2-hiera-large"
    )
    adapters = Components().get("sansa")
    weights = adapters.variant("universal").weights
    assert adapters.kind == "backbone" and weights.licence == "MIT" and weights.revision == ""
    assert weights.url("https://hub.example") == weights.direct
    assert weights.direct.startswith("https://github.com/ClaudiaCuttano/SANSA/releases/download/")


def test_the_in_tree_seggpt_is_one_pinned_checkpoint_read_by_its_own_worker():
    component = load_component(SEGGPT)
    assert component.id == "seggpt" and component.extra == "seggpt" and "transformers" in component.requires
    assert component.worker.name == "seggpt_regions.py" and component.near_duplicates is False
    variant = component.variant("vit-large")
    assert all(component.default_variant(kind) is variant for kind in ("cpu", "mps", "cuda"))
    assert variant.weights is not None and variant.weights.licence == "Apache-2.0"
    assert len(variant.weights.revision) == 40 and len(variant.weights.sha256) == 64
    assert variant.weights.file == "model.safetensors" and component.size_of(None) == 448


def test_the_in_tree_cnns_are_pinned_imagenet_networks_run_by_the_backbone_worker():
    convnext, efficientnet = load_component(CONVNEXT), load_component(EFFICIENTNET)
    assert convnext.output["token"] == "avg" and efficientnet.output["token"] == "avg"
    assert convnext.worker == load_component(DINOV2).worker == efficientnet.worker
    tiny = convnext.variant("tiny")
    assert all(convnext.default_variant(kind) is tiny for kind in ("cpu", "mps", "cuda"))
    assert tiny.model == "convnext_tiny.fb_in22k_ft_in1k" and tiny.dim == 768 and tiny.alias == "convnext-t"
    assert tiny.weights is not None and tiny.weights.licence == "Apache-2.0"
    assert len(tiny.weights.sha256) == 64
    assert convnext.size_of(None) == 224 and convnext.size_of(384) == 384
    with pytest.raises(ValueError):
        convnext.size_of(448)
    assert efficientnet.variant("b0").dim == 1280


def test_the_in_tree_wideresnet_is_a_pinned_imagenet_network_with_the_sizes_of_patchcore():
    component = load_component(WIDERESNET)
    variant = component.variant("wrn50")
    assert variant.model == "wide_resnet50_2.tv_in1k" and variant.alias == "wideresnet-50"
    assert variant.weights is not None and variant.weights.licence == "BSD-3-Clause"
    assert len(variant.weights.sha256) == 64 and len(variant.weights.revision) == 40
    assert component.worker == load_component(DINOV2).worker
    assert component.size_of(None) == 256 and component.size_of(320) == 320
    with pytest.raises(ValueError):
        component.size_of(448)


def test_the_in_tree_rfdetr_is_a_detector_of_five_apache_variants_with_their_architecture():
    component = Components().get("rfdetr")
    assert component.kind == "detector" and component.extra == "rfdetr"
    assert [variant.id for variant in component.variants] == ["nano", "small", "medium", "base", "large"]
    for variant in component.variants:
        assert variant.weights.repo == f"Roboflow/rf-detr-{variant.id}"
        assert variant.weights.licence == "Apache-2.0" and variant.weights.file == "model.safetensors"
    base = component.variant_config(component.variant("base"))
    assert base["resolution"] == 560 and base["backbone_config"]["patch_size"] == 14
    assert base["backbone_config"]["hidden_size"] == 384  # the component's own, kept under the variant's
    assert component.variant_config(component.variant("nano"))["decoder_layers"] == 2
    assert component.default_variant("cpu").id == "nano" and component.default_variant("cuda").id == "base"


def test_the_in_tree_resnet_is_a_backbone_of_two_apache_timm_variants():
    component = Components().get("resnet")
    assert component.kind == "backbone" and component.extra == "ml"
    assert [variant.id for variant in component.variants] == ["r18", "r34"]
    for variant in component.variants:
        assert variant.weights.repo == f"timm/{variant.model}" and variant.weights.licence == "Apache-2.0"
    assert component.default_variant("cpu").id == "r18" and component.default_variant("cuda").id == "r34"


def test_the_in_tree_maskrcnn_is_a_detector_whose_weights_come_from_the_official_host():
    component = Components().get("maskrcnn")
    assert component.kind == "detector" and component.extra == "maskrcnn"
    weights = component.variant("r50fpn").weights
    assert weights.url("https://hub.example") == weights.direct
    assert weights.direct.startswith("https://download.pytorch.org/models/") and weights.revision == ""
    assert component.variant_config(component.variant("r50fpn"))["resolution"] == 512


def test_a_direct_address_outside_the_official_host_is_refused():
    data = json.loads(MASKRCNN.read_text(encoding="utf-8"))
    data["variants"][0]["weights"]["direct"] = "https://example.com/model.pth"
    with pytest.raises(ComponentError, match="direct"):
        validate_component(data, MASKRCNN)


def test_the_in_tree_owlv2_is_a_padded_detector_of_two_apache_ensemble_variants():
    component = Components().get("owlv2")
    assert component.kind == "detector" and component.extra == "owl"
    assert component.preprocessing["resize"] == "pad" and component.preprocessing["size"] == 960
    assert [variant.id for variant in component.variants] == ["base", "large"]
    for variant in component.variants:
        assert variant.weights.repo.startswith("google/owlv2-") and variant.weights.repo.endswith("-ensemble")
        assert variant.weights.licence == "Apache-2.0" and variant.weights.file == "model.safetensors"
    base = component.variant_config(component.variant("base"))
    large = component.variant_config(component.variant("large"))
    assert (base["resolution"], base["vision_config"]["patch_size"]) == (960, 16)
    assert (large["resolution"], large["vision_config"]["patch_size"]) == (1008, 14)
    assert base["logit_scale_init_value"] == large["logit_scale_init_value"]  # the component's, kept
    assert component.default_variant("cpu").id == "base" and component.default_variant("cuda").id == "base"


def test_the_in_tree_deimv2_is_a_research_only_detector_of_four_light_coco_variants():
    component = Components().get("deimv2")
    assert component.kind == "detector" and component.extra == "deimv2"
    assert [variant.id for variant in component.variants] == ["atto", "femto", "pico", "n"]
    sizes = {variant.id: component.variant_config(variant)["resolution"] for variant in component.variants}
    assert sizes == {"atto": 320, "femto": 416, "pico": 640, "n": 640}
    for variant in component.variants:
        assert variant.weights.repo.startswith("Intellindust/DEIMv2_HGNetv2_")
        assert variant.weights.file == "model.safetensors" and len(variant.weights.revision) == 40
        assert component.variant_config(variant)["HGNetv2"]["use_lab"] is True
    assert "HybridEncoder" in component.variant_config(component.variant("n"))
    assert "LiteEncoder" in component.variant_config(component.variant("atto"))
    assert component.default_variant("cpu").id == "n"


def test_the_in_tree_dfine_is_a_detector_of_five_apache_coco_variants_at_640():
    component = Components().get("dfine")
    assert component.kind == "detector" and component.extra == "dfine"
    assert [variant.id for variant in component.variants] == ["nano", "small", "medium", "large", "xlarge"]
    for variant in component.variants:
        assert variant.weights.repo == f"ustc-community/dfine-{variant.id}-coco"
        assert variant.weights.licence == "Apache-2.0" and variant.weights.file == "model.safetensors"
        assert component.variant_config(variant)["resolution"] == 640
    nano = component.variant_config(component.variant("nano"))
    assert nano["feat_strides"] == [16, 32] and nano["backbone_config"]["model_type"] == "hgnet_v2"
    assert component.variant_config(component.variant("xlarge"))["encoder_hidden_dim"] == 384
    assert component.preprocessing["mean"] == [0.0, 0.0, 0.0] and component.preprocessing["std"] == [
        1.0,
        1.0,
        1.0,
    ]
    assert component.default_variant("cpu").id == "nano" and component.default_variant("cuda").id == "medium"


def test_the_in_tree_dinov3_is_one_pinned_small_variant_under_its_own_licence():
    component = load_component(DINOV3)
    assert component.id == "dinov3" and component.output["token"] == "cls"
    assert component.preprocessing["multiple_of"] == 16
    small = component.variant("vits16")
    assert small.model == "vit_small_patch16_dinov3.lvd1689m" and small.dim == 384
    assert (
        small.weights.repo == "timm/vit_small_patch16_dinov3.lvd1689m"
        and small.weights.licence == "dinov3-license"
    )
    assert component.default_variant("cpu").id == "vits16"
    large = component.variant("vitl16")
    assert large.model == "vit_large_patch16_dinov3.lvd1689m" and large.dim == 1024
    assert large.weights.licence == "dinov3-license" and len(large.weights.sha256) == 64
    assert large.default_for == ()


def test_dinov2_and_siglip2_embeddings_never_share_a_cache():
    dinov2, siglip2 = load_component(DINOV2), load_component(SIGLIP2)
    dino = extractor_description(dinov2, dinov2.variant("vitb14"), 224)
    sig = extractor_description(siglip2, siglip2.variant("vitb16"), 224)
    assert dino["component"] == "dinov2" and sig["component"] == "siglip2"
    assert extractor_fingerprint(dino) != extractor_fingerprint(sig)
    # the component alone already splits the cache, whatever else matches
    assert extractor_fingerprint({**sig, "component": "dinov2"}) != extractor_fingerprint(sig)


def test_the_fingerprint_changes_with_every_choice_that_changes_an_embedding():
    component = load_component(DINOV2)
    small = component.variant("vits14")
    base = extractor_description(component, small, 224)
    fingerprint = extractor_fingerprint(base)
    assert len(fingerprint) == 16 and fingerprint == extractor_fingerprint(dict(base))
    assert extractor_fingerprint(extractor_description(component, small, 448)) != fingerprint
    assert (
        extractor_fingerprint(extractor_description(component, component.variant("vitb14"), 224))
        != fingerprint
    )
    assert "views" not in base and extractor_description(component, small, 224, 1) == base
    for views in (4, 8):  # the rotation option has its own cache, each variant apart
        turned = extractor_description(component, small, 224, views)
        assert turned["views"] == views and extractor_fingerprint(turned) != fingerprint
    assert extractor_fingerprint(extractor_description(component, small, 224, 4)) != extractor_fingerprint(
        extractor_description(component, small, 224, 8)
    )
    for key, value in (("interpolation", "bilinear"), ("decode_mode", "other"), ("mean", [0.5, 0.5, 0.5])):
        assert extractor_fingerprint({**base, key: value}) != fingerprint


def test_the_catalogue_finds_by_id_variant_or_alias(fake_components):
    catalogue = Components()
    assert catalogue.damaged == {}
    assert catalogue.find("dinov2-s")[1].id == "vits14"
    assert catalogue.find("dinov2:vitb14")[1].id == "vitb14"
    assert catalogue.find("dinov2")[1] is None
    assert catalogue.find("siglip2-b") == (
        catalogue.get("siglip2"),
        catalogue.get("siglip2").variant("vitb16"),
    )
    assert catalogue.requires() == [
        "mobile_sam",
        "open_clip",
        "safetensors",
        "sam2",
        "scipy",
        "segment_anything_hq",
        "timm",
        "torch",
        "torchvision",
        "transformers",
    ]
    with pytest.raises(ComponentNotFound):
        catalogue.find("nothing")
    with pytest.raises(ComponentNotFound):
        catalogue.get("nothing")
    assert fake_components.get("fakenet").variant("tiny").weights is None


def test_a_damaged_or_repeated_file_is_listed_not_offered(tmp_path, component_kit):
    root = component_kit.write(tmp_path / "c")
    (root / "broken.json").write_text("{", encoding="utf-8")
    other = component_kit.write(tmp_path / "d")
    catalogue = Components((root, other))
    assert set(catalogue.components) == {"fakenet"}
    assert set(catalogue.damaged) == {"broken", "fakenet"}


def bad(kit, change):
    data = kit.data(
        {
            "file": "m.bin",
            "repo": "r/m",
            "revision": "a" * 40,
            "sha256": "b" * 64,
            "bytes": 3,
            "licence": "MIT",
        }
    )
    change(data)
    return data


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda d: d.update(id="other"), "id"),
        (lambda d: d.update(component_version=0), "component_version"),
        (lambda d: d.update(kind="detector_base"), "kind"),
        (lambda d: d.update(name={"pt": "x"}), "name"),
        (lambda d: d.update(requires=[""]), "requires"),
        (lambda d: d["licence"].pop("source"), "licence.source"),
        (lambda d: d["output"].update(token="mean"), "output.token"),
        (lambda d: d.update(near_duplicates="no"), "near_duplicates"),
        (lambda d: d["preprocessing"].update(resize="crop"), "preprocessing.resize"),
        (lambda d: d["preprocessing"].update(sizes=[50]), "preprocessing.sizes"),
        (lambda d: d["preprocessing"].update(mean=[1, 2]), "preprocessing.mean"),
        (lambda d: d.update(variants=[]), "variants"),
        (lambda d: d["variants"].append(copy.deepcopy(d["variants"][0])), "variants.id"),
        (lambda d: d["variants"][0].update(batch={"cpu": 1}), "variants.0.batch"),
        (lambda d: d["variants"][0].update(dim=0), "variants.0.dim"),
        (lambda d: d["variants"][0].update(default_for=["tpu"]), "variants.0.default_for"),
        (lambda d: d["variants"][0]["weights"].update(revision="main"), "variants.0.weights.revision"),
        (lambda d: d["variants"][0]["weights"].update(sha256="xyz"), "variants.0.weights.sha256"),
        (
            lambda d: d["variants"][0]["weights"].update(direct="http://host/file"),
            "variants.0.weights.direct",
        ),
        (lambda d: d["variants"][0]["weights"].update(bytes=0), "variants.0.weights.bytes"),
        (lambda d: d["variants"][0]["weights"].update(file="../m.bin"), "variants.0.weights.file"),
        (lambda d: d["variants"][0].update(weights="x"), "variants.0.weights"),
        (lambda d: d.update(worker="../../outside.py"), "worker"),
        (lambda d: d["variants"].__setitem__(0, "x"), "variants.0"),
        (lambda d: d.update(config=[1]), "config"),
        (lambda d: d["variants"][0].update(config="x"), "variants.0.config"),
    ],
)
def test_the_validator_names_the_field_at_fault(tmp_path, component_kit, change, field):
    root = component_kit.write(tmp_path / "c")
    with pytest.raises(ComponentError) as raised:
        validate_component(bad(component_kit, change), root / "fakenet.json")
    assert raised.value.field == field


def test_weights_can_have_their_own_https_address_instead_of_a_hub_commit():
    teacher = load_component(COMPONENTS_DIR / "efficientad.json")
    weights = teacher.variant("small").weights
    assert weights is not None and weights.repo == "" and weights.revision == ""
    assert weights.url("https://hub") == weights.direct and weights.direct.startswith("https://github.com/")
    assert teacher.variant("medium").weights == weights
    penalty = load_component(COMPONENTS_DIR / "imagenette.json")
    assert penalty.kind == "dataset" and penalty.variant("160").weights is not None
    assert penalty.variant("160").weights.file.endswith(".tgz")
    assert "ImageNet" in penalty.variant("160").weights.licence


def test_the_in_tree_openclip_is_a_pinned_safetensors_file_of_its_own_extra():
    component = load_component(COMPONENTS_DIR / "openclip.json")
    variant = component.variant("vitb16")
    assert component.extra == "openclip" and component.requires == ("torch", "open_clip")
    assert variant.model == "ViT-B-16" and variant.weights is not None
    assert variant.weights.file == "open_clip_model.safetensors" and variant.weights.licence == "MIT"
    assert len(variant.weights.sha256) == 64 and len(variant.weights.revision) == 40
    assert component.size_of(None) == 224


def test_the_in_tree_dinov2_with_registers_is_pinned_and_has_the_sizes_of_dinomaly():
    component = load_component(COMPONENTS_DIR / "dinov2reg.json")
    assert (
        component.default_variant("cpu").id == "vits14" and component.default_variant("cuda").id == "vitb14"
    )
    for variant in component.variants:
        assert "reg4_dinov2" in variant.model and variant.weights is not None
        assert variant.weights.licence == "Apache-2.0" and len(variant.weights.sha256) == 64
        assert len(variant.weights.revision) == 40
    assert component.size_of(None) == 224 and component.size_of(448) == 448
    with pytest.raises(ValueError):
        component.size_of(336)


def test_a_file_that_is_not_an_object_or_not_json_is_refused(tmp_path):
    with pytest.raises(ComponentError):
        validate_component([], tmp_path / "x.json")
    path = tmp_path / "x.json"
    path.write_text(json.dumps("text"), encoding="utf-8")
    with pytest.raises(ComponentError):
        load_component(path)
    with pytest.raises(ComponentError):
        load_component(tmp_path / "missing.json")


def test_check_installed_refuses_a_missing_module_or_a_silent_python():
    component = load_component(DINOV2)
    check_installed(component, probe({"torch": "2", "timm": "1"}))
    with pytest.raises(ComponentNotInstalled) as raised:
        check_installed(component, probe({"torch": "2", "timm": None}))
    assert raised.value.params["missing"] == "timm" and raised.value.params["extra"] == "ml"
    assert raised.value.params["name"]["en"] == "PyTorch image models (timm)"
    with pytest.raises(MlPythonUnavailable):
        check_installed(component, probe({}, ok=False))
