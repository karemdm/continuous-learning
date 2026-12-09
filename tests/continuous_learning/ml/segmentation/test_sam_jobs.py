from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.ml.segmentation.sam_jobs import covering_job, family_of, interactive_component


def test_a_family_runs_each_click_to_segment_network():
    assert family_of("sam21") == "int-sam21"
    assert family_of("mobilesam") == "int-mobilesam"


def test_only_the_click_to_segment_networks_are_accepted():
    with pytest.raises(InvalidRequest):
        interactive_component(None, "dinov2")


def choice():
    return SimpleNamespace(
        component=SimpleNamespace(id="sam21"), variant=SimpleNamespace(id="tiny"), precision="fp16"
    )


class Queue:
    def __init__(self, found):
        self.found = found

    def find_active(self, kind, project_id, params):
        self.asked = (kind, project_id, params)
        return self.found


def test_an_encoding_of_the_same_network_covers_the_images_it_lists():
    job = SimpleNamespace(params={"images": "a,b,c"})
    assert covering_job(Queue(job), "p0001", choice(), "cpu", ["a", "b"]) is job
    assert covering_job(Queue(job), "p0001", choice(), "cpu", ["a", "d"]) is None


def test_an_encoding_without_a_list_covers_every_image_and_none_means_no_job():
    job = SimpleNamespace(params={})
    assert covering_job(Queue(job), "p0001", choice(), "cpu", ["x"]) is job
    assert covering_job(Queue(None), "p0001", choice(), "cpu", ["x"]) is None
