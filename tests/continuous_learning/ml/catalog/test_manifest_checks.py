import pytest

from continuous_learning.ml.catalog.manifest_checks import (
    ManifestError,
    require,
    subset,
    texts,
    validate_param,
    validate_params,
    value_fits,
)

LABEL = {"pt": "a", "en": "b"}


def test_require_reads_a_field_of_the_asked_type():
    assert require({"n": 3}, "n", int) == 3
    for data in ({}, {"n": "3"}, {"n": True}):
        with pytest.raises(ManifestError, match="block.n"):
            require(data, "n", int, "block.")


def test_subset_and_texts_refuse_what_is_not_allowed():
    assert subset(["a"], frozenset({"a", "b"}), "f") == ("a",)
    with pytest.raises(ManifestError, match="f"):
        subset(["c"], frozenset({"a"}), "f")
    assert texts(LABEL, "x") == LABEL
    with pytest.raises(ManifestError, match="x"):
        texts({"pt": "a"}, "x")


def test_value_fits_checks_type_enum_and_range():
    spec = {"type": "integer", "minimum": 1, "maximum": 10}
    assert value_fits(spec, 5)
    assert not value_fits(spec, 0) and not value_fits(spec, 11) and not value_fits(spec, True)
    assert not value_fits({"type": "string", "enum": ["a"]}, "b")


def test_enum_labels_need_one_text_per_value_in_every_language():
    spec = {"type": "integer", "enum": [4, 8], "default": 4, "x-label": LABEL}
    validate_param("dim", {**spec, "x-enum-labels": {"4": LABEL, "8": LABEL}})
    wrong = (
        {**spec, "x-enum-labels": {"4": LABEL}},
        {**spec, "x-enum-labels": {"4": LABEL, "8": LABEL, "16": LABEL}},
        {**spec, "x-enum-labels": {"4": LABEL, "8": {"pt": "c"}}},
        {"type": "integer", "default": 4, "x-label": LABEL, "x-enum-labels": {"4": LABEL}},
    )
    for bad in wrong:
        with pytest.raises(ManifestError, match="x-enum-labels"):
            validate_param("dim", bad)


def test_a_parameter_outside_the_subset_is_refused():
    base = {"type": "integer", "default": 4, "x-label": LABEL}
    for bad, field in (
        ({**base, "pattern": "x"}, "params.dim"),
        ({**base, "type": "array"}, "params.dim.type"),
        ({**base, "default": "4"}, "params.dim.default"),
        ({**base, "x-default-by-device": {"tpu": 4}}, "params.dim.x-default-by-device.tpu"),
        ({**base, "x-fingerprint": "other"}, "params.dim.x-fingerprint"),
    ):
        with pytest.raises(ManifestError) as caught:
            validate_param("dim", bad)
        assert caught.value.field == field


def test_validate_params_needs_an_object_schema():
    schema = {"type": "object", "properties": {"dim": {"type": "integer", "default": 4, "x-label": LABEL}}}
    assert validate_params(schema) == schema
    with pytest.raises(ManifestError, match="params"):
        validate_params({"type": "array"})


def test_a_parameter_used_only_with_another_names_a_parameter_and_a_value_that_exist():
    method = {"type": "string", "enum": ["lora", "last_blocks"], "default": "lora", "x-label": LABEL}
    blocks = {"type": "integer", "default": 2, "x-label": LABEL, "x-only-with": {"method": "last_blocks"}}
    schema = {"type": "object", "properties": {"method": method, "blocks": blocks}}
    assert validate_params(schema) == schema
    for needs in ({"method": "other"}, {"gone": True}, {"blocks": 2}, ["method"]):
        bad = {"type": "object", "properties": {"method": method, "blocks": {**blocks, "x-only-with": needs}}}
        with pytest.raises(ManifestError, match="x-only-with"):
            validate_params(bad)
