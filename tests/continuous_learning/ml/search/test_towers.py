import json

import pytest

from continuous_learning.core.errors_ml import ComponentNotFound
from continuous_learning.ml.catalog.component_types import ComponentError
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.weights import weights_path
from continuous_learning.ml.search.towers import (
    TOKENIZER_ID,
    TOWERS_FILE,
    default_towers,
    find_tower,
    read_towers,
    text_parts,
)


def test_every_variant_of_the_image_text_backbones_has_a_pinned_text_tower():
    towers = default_towers()
    components = Components()
    assert {tower.component for tower in towers} == {"siglip2", "pe", "tips"}
    for name in ("siglip2", "pe", "tips"):
        for variant in components.get(name).variants:
            tower = find_tower(towers, name, variant.id)
            assert tower.weights.sha256 and tower.weights.bytes > 0 and tower.weights.licence == "Apache-2.0"
            assert tower.loader in ("open_clip", "tips") and tower.context in (32, 64)
    assert find_tower(towers, "siglip2", "vitb16").tokenizer is not None
    assert find_tower(towers, "pe", "vit-s384").tokenizer is None  # the CLIP tokenizer OpenCLIP ships


def test_a_backbone_without_a_text_tower_cannot_search():
    with pytest.raises(ComponentNotFound):
        find_tower(default_towers(), "dinov2", "vits14")


def test_the_files_of_a_tower_are_cached_like_the_weights_of_a_component(tmp_path):
    components = Components()
    tips = text_parts(components, find_tower(default_towers(), "tips", "tipsv2-b14"))
    assert [variant.id for _, variant in tips] == ["tipsv2-b14-text", TOKENIZER_ID]
    small = text_parts(components, find_tower(default_towers(), "tips", "tipsv1-s14"))
    # the tokenizer is one file for every variant of the component
    assert weights_path(tmp_path, *tips[1]) == weights_path(tmp_path, *small[1])
    assert weights_path(tmp_path, *tips[0]).name.startswith("tips-tipsv2-b14-text-")
    assert len(text_parts(components, find_tower(default_towers(), "pe", "vit-t384"))) == 1


def test_a_file_that_is_not_pinned_is_refused(tmp_path):
    data = json.loads(TOWERS_FILE.read_text(encoding="utf-8"))
    data["towers"][0]["weights"]["revision"] = "main"
    path = tmp_path / "towers.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ComponentError, match="revision"):
        read_towers(path)
