import json

import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.ml.learning.auto_learn_setting import (
    DEFAULT_EVERY,
    AutoLearnSetting,
    auto_learn_path,
    read_auto_learn,
    write_auto_learn,
)

TYPE = "classification"


def test_a_type_without_a_file_is_off_and_counts_every_ten(tmp_path):
    assert read_auto_learn(tmp_path, TYPE) == AutoLearnSetting(enabled=False, every=DEFAULT_EVERY)
    assert DEFAULT_EVERY == 20


def test_the_setting_round_trips_and_keeps_the_other_types(tmp_path):
    write_auto_learn(tmp_path, TYPE, AutoLearnSetting(True, 35))
    write_auto_learn(tmp_path, "detection", AutoLearnSetting(False, 5))
    assert read_auto_learn(tmp_path, TYPE) == AutoLearnSetting(True, 35)
    assert read_auto_learn(tmp_path, "detection") == AutoLearnSetting(False, 5)
    stored = json.loads(auto_learn_path(tmp_path).read_text(encoding="utf-8"))
    assert stored["format_version"] == 1 and set(stored["types"]) == {TYPE, "detection"}


@pytest.mark.parametrize("every", [4, 1001, 0, -3])
def test_a_value_out_of_range_is_never_written(tmp_path, every):
    with pytest.raises(ValueError):
        write_auto_learn(tmp_path, TYPE, AutoLearnSetting(True, every))
    assert not auto_learn_path(tmp_path).exists()


@pytest.mark.parametrize(
    "value",
    [{"enabled": "yes", "every": 20}, {"enabled": True, "every": 2}, {"enabled": True, "every": True}, 7],
)
def test_a_damaged_value_is_reported(tmp_path, value):
    path = auto_learn_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"format_version": 1, "types": {TYPE: value}}), encoding="utf-8")
    with pytest.raises(DamagedFile):
        read_auto_learn(tmp_path, TYPE)
