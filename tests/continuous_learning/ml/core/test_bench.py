import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_data import FolderNotFound
from continuous_learning.core.errors_ml import ComponentNotFound, WeightsConsentRequired
from continuous_learning.ml.catalog.components import COMPONENTS_DIR, Components, variant_parts
from continuous_learning.ml.catalog.families import Families, resolve_params
from continuous_learning.ml.core import bench
from continuous_learning.ml.core.bench import (
    BENCH_FILE,
    BenchContext,
    PeakMemory,
    bench_images,
    bench_masks,
    bench_references,
    click_items,
    click_measures,
    click_prompts,
    measured,
    record,
    run_bench,
    run_family_bench,
    run_interactive_bench,
)
from continuous_learning.ml.core.runner import Limits, Outcome
from continuous_learning.ml.detection.detect_choice import DetectChoice
from continuous_learning.ml.envs.devices import DeviceProbe

FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)


@pytest.fixture
def devices():
    return DeviceProbe(Path(sys.executable), [])


def test_bench_on_generated_images_measures_and_records(tmp_path, fake_components, devices):
    echoed = []
    result = run_bench(
        tmp_path, fake_components, devices, "fakenet-t", "cpu", 6, echo=echoed.append, limits=FAST
    )
    assert (result["component"], result["variant"], result["device"], result["n"]) == (
        "fakenet",
        "tiny",
        "cpu",
        6,
    )
    assert result["embedded"] == 6 and result["source"] == "generated"
    assert result["images_per_second"] > 0 and result["peak_ram_mb"] > 0
    assert echoed[0].startswith("fakenet Tiny on cpu") and echoed[-1] == "  6/6"
    saved = json.loads((tmp_path / BENCH_FILE).read_text(encoding="utf-8"))
    assert saved["results"]["fakenet:tiny:cpu"]["n"] == 6
    assert not (tmp_path / "runs" / "bench").exists()


def test_bench_on_a_folder_leaves_masks_out_and_keeps_other_results(
    tmp_path, fake_components, devices, dataset
):
    root = dataset.build(tmp_path / "data", {"Crack": 3, "Free": 3}, masks=True)
    record(tmp_path / "ws", "other:x:cpu", {"n": 1})
    result = run_bench(
        tmp_path / "ws", fake_components, devices, "fakenet", "cpu", 4, root, limits=FAST, echo=print
    )
    assert (result["source"], result["n"], result["embedded"]) == ("folder", 4, 4)
    images, source = bench_images(root, 100, tmp_path / "unused")
    assert source == "folder" and len(images) == 6 and all(item["path"].endswith(".jpg") for item in images)
    saved = json.loads((tmp_path / "ws" / BENCH_FILE).read_text(encoding="utf-8"))["results"]
    assert set(saved) == {"other:x:cpu", "fakenet:tiny:cpu"}


def test_bench_follows_the_consent_rule_and_needs_a_folder_that_exists(tmp_path, component_kit, devices):
    weights = {
        "file": "m.bin",
        "repo": "o/n",
        "revision": "a" * 40,
        "sha256": "b" * 64,
        "bytes": 5,
        "licence": "X",
    }
    heavy = Components((component_kit.write(tmp_path / "c", weights),))
    with pytest.raises(WeightsConsentRequired):
        run_bench(tmp_path / "ws", heavy, devices, "fakenet", "cpu", 2)
    with pytest.raises(FolderNotFound):
        bench_images(tmp_path / "missing", 2, tmp_path / "g")


def test_the_memory_sampler_reads_a_live_process_and_survives_a_dead_one():
    memory = PeakMemory()
    memory.start(os.getpid())
    assert memory.stop() > 0
    dead = PeakMemory()
    dead.start(2**31 - 1)
    assert dead.stop() == 0
    assert PeakMemory().stop() == 0


def test_the_context_prints_tenths_and_never_cancels():
    lines = []
    context = BenchContext(lines.append)
    for done in range(21):
        context.progress(done, 20)
    context.progress(0, 0)
    assert len(lines) == 11 and not context.cancelled()


def matching_choice(*_args, **_kwargs):
    """The default det-matching-ntt choice on the CPU, without probing the ML Python for torch."""
    family = Families().get("det-matching-ntt")
    variant = family.variants[0]
    return DetectChoice(
        family, variant, "cpu", resolve_params(family, {}, "cpu"), variant_parts(Components(), variant)
    )


def test_a_family_bench_runs_its_predict_with_the_fake_networks_and_records(tmp_path, devices, monkeypatch):
    monkeypatch.setattr(bench, "choose", matching_choice)
    monkeypatch.setattr(bench, "require_consent_all", lambda *_: None)
    monkeypatch.setattr(bench, "component_specs", lambda *_: {})
    echoed = []
    result = run_family_bench(
        tmp_path,
        Families(),
        Components(),
        devices,
        "det-matching-ntt",
        "cpu",
        3,
        echo=echoed.append,
        limits=FAST,
        test={"fake": True},
    )
    variant = matching_choice().variant["id"]
    assert (result["family"], result["variant"], result["device"]) == ("det-matching-ntt", variant, "cpu")
    assert (result["n"], result["predicted"], result["source"]) == (3, 3, "generated")
    assert result["images_per_second"] > 0 and result["peak_ram_mb"] > 0
    assert echoed[0] == f"det-matching-ntt {variant} on cpu"
    saved = json.loads((tmp_path / BENCH_FILE).read_text(encoding="utf-8"))
    assert saved["results"][f"det-matching-ntt:{variant}:cpu"]["predicted"] == 3
    assert not (tmp_path / "runs" / "bench").exists()


def test_a_family_bench_follows_the_consent_rule(tmp_path, devices, monkeypatch):
    monkeypatch.setattr(bench, "choose", matching_choice)
    with pytest.raises(WeightsConsentRequired):
        run_family_bench(tmp_path, Families(), Components(), devices, "det-matching-ntt", "cpu", 2)
    assert not (tmp_path / BENCH_FILE).exists()


def test_the_references_of_a_family_bench_have_one_class_and_no_exemplar(tmp_path):
    target = bench_references(tmp_path)
    assert json.loads(target.read_text(encoding="utf-8")) == {"classes": ["object"]}
    with np.load(target.with_suffix(".npz")) as stored:
        assert stored["vectors"].shape == (0, 0) and stored["labels"].shape == (0,)


def sam_catalogue(folder, name="sam21"):
    """The real component file with one variant, no weights to download and no required module."""
    data = json.loads((COMPONENTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    data["requires"] = []
    data["worker"] = str((COMPONENTS_DIR / data["worker"]).resolve())
    data["variants"] = [{**data["variants"][0], "weights": None}]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    return Components((folder,))


def test_the_click_to_segment_bench_measures_the_encoder_and_the_decoder(tmp_path, devices):
    echoed = []
    components = sam_catalogue(tmp_path / "c")
    result = run_interactive_bench(
        tmp_path, components, devices, "cpu", 2, echo=echoed.append, limits=FAST, test={"fake": True}
    )
    assert (result["family"], result["variant"], result["device"]) == ("int-sam21", "tiny", "cpu")
    assert (result["n"], result["encoded"], result["source"], result["clicks"]) == (2, 2, "generated", 10)
    assert result["encode_seconds"] > 0 and result["decode_seconds"] > 0
    assert result["clicks_to_90"] is None and result["reached_90"] is None
    assert echoed[0].startswith("int-sam21 ") and measured(tmp_path, "int-sam21:tiny:cpu") == result
    assert not (tmp_path / "runs" / "bench").exists()


def test_the_fast_mode_bench_runs_mobilesam_and_records_its_own_family(tmp_path, devices):
    components = sam_catalogue(tmp_path / "c", "mobilesam")
    result = run_interactive_bench(
        tmp_path, components, devices, "cpu", 2, limits=FAST, test={"fake": True}, family="int-mobilesam"
    )
    assert (result["family"], result["variant"]) == ("int-mobilesam", "vit_t")
    assert measured(tmp_path, "int-mobilesam:vit_t:cpu") == result
    assert measured(tmp_path, "int-sam21:tiny:cpu") is None


def test_the_fine_edges_bench_runs_samhq_and_records_its_own_family(tmp_path, devices):
    components = sam_catalogue(tmp_path / "c", "samhq")
    result = run_interactive_bench(
        tmp_path, components, devices, "cpu", 1, limits=FAST, test={"fake": True}, family="int-samhq"
    )
    assert (result["family"], result["variant"]) == ("int-samhq", "tiny")
    assert measured(tmp_path, "int-samhq:tiny:cpu") == result
    assert measured(tmp_path, "int-sam21:tiny:cpu") is None


def test_the_interactive_bench_refuses_a_family_that_is_not_click_to_segment(tmp_path, devices):
    with pytest.raises(ComponentNotFound):
        run_interactive_bench(tmp_path, sam_catalogue(tmp_path / "c"), devices, family="det-matching-ntt")


def test_the_click_to_segment_bench_counts_clicks_on_reference_masks(tmp_path, devices, dataset):
    folder = dataset.build(tmp_path / "data", {"a": 2}, masks=True)
    result = run_interactive_bench(
        tmp_path, sam_catalogue(tmp_path / "c"), devices, "cpu", 2, folder, limits=FAST, test={"fake": True}
    )
    assert result["source"] != "generated" and result["reached_90"].endswith("/2")


def test_measured_reads_a_kept_result_or_none(tmp_path):
    assert measured(tmp_path, "int-sam21:tiny:cpu") is None
    record(tmp_path, "int-sam21:tiny:cpu", {"encode_seconds": 2.0})
    assert measured(tmp_path, "int-sam21:tiny:cpu") == {"encode_seconds": 2.0}
    assert measured(tmp_path, "other") is None
    (tmp_path / BENCH_FILE).write_text("{", encoding="utf-8")
    assert measured(tmp_path, "int-sam21:tiny:cpu") is None


def test_the_reference_masks_are_found_next_to_their_images(tmp_path, dataset):
    folder = dataset.build(tmp_path / "data", {"a": 2}, masks=True)
    images = [
        {"id": "x", "path": str(folder / "a" / "0.jpg")},
        {"id": "y", "path": str(tmp_path / "none.jpg")},
    ]
    assert bench_masks(None, images) == {}
    assert bench_masks(folder, images) == {"x": str(folder / "a" / "0.png")}


def test_the_bench_clicks_are_inside_the_image_and_repeatable():
    clicks = click_prompts(5, seed=3)
    assert clicks == click_prompts(5, seed=3) and len(clicks) == 5
    assert all(0.1 <= value <= 0.9 for point in clicks for value in point)


def test_the_click_measures_are_per_image_and_per_click_and_none_without_masks():
    encoded = Outcome({"encoded": 4, "seconds": 2.0}, False, {"python": "3.12"})
    decoded = Outcome({"seconds": 1.0}, False)
    clicked = Outcome({"items": [{"clicks": 2}, {"clicks": 4}, {"clicks": None}]}, False)
    measures = click_measures(encoded, decoded, clicked, 10)
    assert (measures["encode_seconds"], measures["decode_seconds"], measures["clicks"]) == (0.5, 0.1, 10)
    assert (measures["clicks_to_90"], measures["reached_90"], measures["python"]) == (3.0, "2/3", "3.12")
    plain = click_measures(Outcome({}, False), None, None, 0)
    assert (
        plain["encode_seconds"]
        is plain["decode_seconds"]
        is plain["clicks_to_90"]
        is plain["reached_90"]
        is None
    )


def test_the_click_items_are_clicks_per_image_in_pixels(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (40, 20)).save(path)
    items = click_items([{"id": "a", "path": str(path), "out": "a.npz"}], tmp_path / "masks")
    assert len(items) == bench.CLICKS_PER_IMAGE and items[0]["embedding"] == "a.npz"
    x, y, positive = items[0]["prompt"]["points"][0]
    assert 0 <= x <= 40 and 0 <= y <= 20 and positive == 1
