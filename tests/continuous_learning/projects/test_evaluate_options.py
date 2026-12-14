import json

import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.projects.evaluate_options import (
    options_path,
    read_leave_out_difficult,
    write_leave_out_difficult,
)


def test_the_default_is_off(tmp_path):
    assert read_leave_out_difficult(tmp_path, "detection") is False
    assert not options_path(tmp_path).exists()


def test_the_choice_round_trips_per_type(tmp_path):
    write_leave_out_difficult(tmp_path, "detection", True)
    write_leave_out_difficult(tmp_path, "segmentation", False)
    assert read_leave_out_difficult(tmp_path, "detection") is True
    assert read_leave_out_difficult(tmp_path, "segmentation") is False
    assert read_leave_out_difficult(tmp_path, "classification") is False
    write_leave_out_difficult(tmp_path, "detection", False)
    assert read_leave_out_difficult(tmp_path, "detection") is False


@pytest.mark.parametrize("value", [1, "yes", None, [True]])
def test_a_damaged_value_is_reported(tmp_path, value):
    options_path(tmp_path).write_text(
        json.dumps({"format_version": 1, "types": {"detection": {"leave_out_difficult": value}}}),
        encoding="utf-8",
    )
    with pytest.raises(DamagedFile):
        read_leave_out_difficult(tmp_path, "detection")
