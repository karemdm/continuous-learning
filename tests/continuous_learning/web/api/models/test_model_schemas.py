import pytest
from pydantic import ValidationError

from continuous_learning.web.api.models.model_schemas import ModelExportIn, PredictIn


def test_a_prediction_takes_a_version_from_one_up_or_none():
    assert PredictIn().model is None
    with pytest.raises(ValidationError):
        PredictIn(model=0)


def test_an_export_needs_a_folder():
    assert ModelExportIn(folder="out").confirmed is False
    with pytest.raises(ValidationError):
        ModelExportIn(folder="")
