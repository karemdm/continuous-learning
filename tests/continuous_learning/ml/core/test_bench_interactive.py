import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from continuous_learning.core.errors_ml import ComponentNotFound
from continuous_learning.ml.catalog.components import COMPONENTS_DIR, Components
from continuous_learning.ml.core.bench import measured
from continuous_learning.ml.core.bench_interactive import (
    CLICKS_PER_IMAGE,
    bench_masks,
    click_items,
    click_measures,
    click_prompts,
    run_interactive_bench,
)
from continuous_learning.ml.core.runner import Limits, Outcome
from continuous_learning.ml.envs.devices import DeviceProbe

FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)


@pytest.fixture
def devices():
    return DeviceProbe(Path(sys.executable), [])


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
    assert len(items) == CLICKS_PER_IMAGE and items[0]["embedding"] == "a.npz"
    x, y, positive = items[0]["prompt"]["points"][0]
    assert 0 <= x <= 40 and 0 <= y <= 20 and positive == 1


def test_the_clicks_of_a_turned_photo_are_inside_the_picture_as_shown(tmp_path):
    path = tmp_path / "turned.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored 40 x 20, shown 20 x 40
    Image.new("RGB", (40, 20)).save(path, exif=exif)
    for item in click_items([{"id": "a", "path": str(path), "out": "a.npz"}], tmp_path / "masks"):
        x, y, _ = item["prompt"]["points"][0]
        assert 0 <= x <= 20 and 0 <= y <= 40
