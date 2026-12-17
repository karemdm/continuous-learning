from pathlib import Path

import pytest

from continuous_learning.core.errors_ml import ComponentNotFound
from continuous_learning.ml.catalog.component_types import Component, ComponentError, Variant, Weights

WEIGHTS = Weights(
    file="model.safetensors", repo="org/net", revision="a" * 40, sha256="b" * 64, bytes=1, licence="MIT"
)


def variant(variant_id, default_for=(), config=None):
    return Variant(
        id=variant_id,
        alias=f"net-{variant_id}",
        label=variant_id.upper(),
        model=variant_id,
        dim=8,
        params_m=1.0,
        default_for=default_for,
        batch={"cpu": 1, "mps": 1, "cuda": 1},
        weights=WEIGHTS,
        config=config or {},
    )


def component(*variants, config=None):
    return Component(
        id="net",
        version=1,
        kind="backbone",
        name={"en": "Net", "pt": "Net"},
        extra="net",
        requires=(),
        worker=Path("worker.py"),
        licence={},
        preprocessing={"size": 224, "sizes": [224, 448]},
        output={},
        variants=variants,
        config=config or {},
    )


def test_the_error_names_the_field_and_the_reason():
    error = ComponentError("variants.0.dim", "must be positive")
    assert (error.field, error.reason, str(error)) == (
        "variants.0.dim",
        "must be positive",
        "variants.0.dim: must be positive",
    )


def test_a_hub_file_is_read_at_its_pinned_commit_and_a_direct_one_at_its_address():
    assert WEIGHTS.url("https://hub/") == f"https://hub/org/net/resolve/{'a' * 40}/model.safetensors"
    direct = Weights(
        file="w.pth", repo="", revision="", sha256="b" * 64, bytes=1, licence="BSD", direct="https://x/w.pth"
    )
    assert direct.url("https://hub") == "https://x/w.pth"


def test_a_variant_is_found_by_id_and_the_default_follows_the_device():
    small, large = variant("s", ("cpu",)), variant("l", ("cuda",))
    net = component(small, large)
    assert net.variant("l") is large
    assert net.default_variant("cuda") is large and net.default_variant("mps") is small
    with pytest.raises(ComponentNotFound):
        net.variant("xl")


def test_the_variant_configuration_lies_over_the_component_one_level_deep():
    net = component(config={"arch": "a", "backbone": {"depth": 1, "width": 2}})
    merged = net.variant_config(variant("s", config={"backbone": {"depth": 3}}))
    assert merged == {"arch": "a", "backbone": {"depth": 3, "width": 2}}


def test_a_size_is_one_of_the_listed_ones_or_the_fixed_one_of_its_variant():
    fixed = variant("f", config={"size": 384})
    net = component(fixed)
    assert net.size_of(None) == 224 and net.size_of(448) == 448
    assert net.size_of(None, fixed) == 384
    with pytest.raises(ValueError):
        net.size_of(224, fixed)
    with pytest.raises(ValueError):
        net.size_of(225)
