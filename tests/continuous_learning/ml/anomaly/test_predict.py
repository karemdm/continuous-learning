"""Tests of anomaly.predict."""

from tests.continuous_learning.ml.anomaly.conftest import TYPE, populate

from continuous_learning.ml.learning.finetune import submit_predict
from continuous_learning.ml.versions.models import list_cards, version_dir
from continuous_learning.ml.versions.versions import read_answers, write_current


def suggest(kit):
    job = submit_predict(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.components, kit.devices, kit.pid, TYPE
    )
    return kit.scheduler.wait(job.id, timeout=60)


def test_the_current_version_answers_the_images_added_after_it_without_a_new_version(kit):
    populate(kit)
    assert kit.learn().state == "done"
    card = list_cards(kit.project_dir, TYPE)[-1]
    write_current(kit.project_dir, TYPE, card["number"])
    before = read_answers(kit.project_dir, card["number"])
    added = [kit.add("new0", "newpart0", 101), kit.add("new1", "newpart1", 102, defect=True)]
    ended = suggest(kit)
    assert ended.state == "done", ended.error
    assert ended.result["predicted"] == 2 and ended.result["suggested"] == 2
    assert [item["number"] for item in list_cards(kit.project_dir, TYPE)] == [card["number"]]
    answers = read_answers(kit.project_dir, card["number"])
    assert {image_id: answers[image_id] for image_id in before} == before  # old answers are kept as they were
    shown = {i: kit.labels.get(kit.pid, i, annotation_type=TYPE).suggestions[0]["class"] for i in added}
    assert shown == {added[0]: kit.normal, added[1]: kit.defect}
    assert all((version_dir(kit.project_dir, card["number"]) / "maps" / f"{i}.npy").is_file() for i in added)
    assert suggest(kit).result["predicted"] == 0  # nothing new to answer
