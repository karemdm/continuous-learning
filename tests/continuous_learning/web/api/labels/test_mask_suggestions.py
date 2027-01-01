import base64
import json

import numpy as np
from tests.continuous_learning.web.api.models.conftest import MASKS, masks_with_reference, train_masks

from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.shapes.mask_pixels import encode_png
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.web.api.labels.mask_suggestions import live_masks

LEVEL_WORDS = {"likely", "uncertain"}


def block(top, left, bottom, right):
    pixels = np.zeros((60, 80), dtype=bool)
    pixels[top:bottom, left:right] = True
    return pixels


def suggest(client, pid, image_id, kind="mask", model=1, run="j1"):
    guesses = [
        MaskGuess("c001", block(0, 0, 20, 20), 0.9, "likely"),
        MaskGuess("c002", block(30, 30, 50, 70), 0.4, "uncertain"),
    ]
    if kind == "region":
        guesses = [MaskGuess("c001", block(0, 0, 10, 10) | block(40, 40, 55, 70), 0.8, "likely")]
    client.app.state.labels.suggest_masks_many(
        pid, [(image_id, guesses, model, run)], kind=kind, annotation_type="segmentation"
    )


def paths(pid, image_id):
    return f"/api/projects/{pid}{MASKS}/suggestions/{image_id}"


def test_the_suggestions_of_an_image_are_listed_in_review_order_without_pixels(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    suggest(client, pid, ids[24])
    shown = client.get(paths(pid, ids[24])).json()
    assert shown["has_suggestion"] and (shown["model"], shown["run"]) == (1, "j1")
    assert [(item["id"], item["kind"], item["class_id"]) for item in shown["masks"]] == [
        ("s1", "mask", "c002"),
        ("s2", "mask", "c001"),
    ]
    assert {item["level"] for item in shown["masks"]} <= LEVEL_WORDS
    assert all(
        set(item) == {"id", "kind", "class_id", "bbox", "area", "score", "level", "check", "track"}
        and item["check"] is False
        and item["track"] is None
        for item in shown["masks"]
    )
    assert shown["provides_scores"] is True and shown["rejected_masks"] == 0


def hard_regions(tmp_path, pid):
    path = tmp_path / "ws" / "projects" / pid / "models" / "m1" / "card.json"
    card = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(
        json.dumps({**card, "output": "region_probs", "provides_scores": False}), encoding="utf-8"
    )


def test_a_version_of_objects_gives_scores_and_one_of_hard_regions_none(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-instance")
    suggest(client, pid, ids[24])
    assert client.get(paths(pid, ids[24])).json()["provides_scores"] is True  # every mask kept its score
    hard_regions(tmp_path, pid)
    assert client.get(paths(pid, ids[24])).json()["provides_scores"] is False
    suggest(client, pid, ids[23], model=9)  # a card that cannot be read says nothing
    assert client.get(paths(pid, ids[23]) + "?include_reference=true").json()["provides_scores"] is None


def test_the_scores_follow_the_version_of_the_suggestions_on_screen(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-instance")
    hard_regions(tmp_path, pid)
    train_masks(client, pid, "fake-semantic")  # m2 gives scores
    suggest(client, pid, ids[24], model=1)  # an image partly reviewed still holds the suggestions of m1
    shown = client.get(paths(pid, ids[24])).json()
    assert (shown["model"], shown["provides_scores"]) == (1, False)
    assert client.get(scope(pid, "summary")).json()["provides_scores"] is True


def test_the_pixels_of_a_suggestion_are_served_as_a_png_of_the_image(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    suggest(client, pid, ids[24])
    sent = client.get(f"{paths(pid, ids[24])}/masks/s2.png")
    assert sent.status_code == 200 and sent.headers["content-type"] == "image/png"
    assert sent.content.startswith(b"\x89PNG")
    missing = client.get(f"{paths(pid, ids[24])}/masks/s9.png")
    assert (missing.status_code, missing.json()["code"]) == (409, "no_suggestion")
    other = client.get(f"/api/projects/{pid}/types/classification/suggestions/{ids[24]}/masks/s1.png")
    assert other.status_code in (404, 422)


def test_a_suggestion_of_an_image_kept_to_measure_is_held_back_unless_asked(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    suggest(client, pid, ids[12])
    assert client.get(paths(pid, ids[12])).json()["masks"] == []
    assert client.get(f"{paths(pid, ids[12])}/masks/s1.png").status_code == 409
    asked = client.get(paths(pid, ids[12]) + "?include_reference=true").json()
    assert len(asked["masks"]) == 2
    assert [item["score"] for item in asked["masks"]] == [None, None]  # kept to measure: no score
    assert client.get(f"{paths(pid, ids[12])}/masks/s1.png?include_reference=true").status_code == 200


def review(client, pid, image_id, rev, ops, **extra):
    return client.post(f"{paths(pid, image_id)}/review", json={"rev": rev, "ops": ops, **extra})


def test_a_check_on_an_image_marked_empty_is_flagged_and_accepting_it_takes_the_mark_off(
    client, tmp_path, make_image
):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    labels, image = client.app.state.labels, ids[24]
    marked = labels.set_shapes(pid, image, [], 0, annotation_type="segmentation", complete=True)
    found = [MaskGuess("c001", block(0, 0, 20, 20), 0.9, "likely")]
    labels.suggest_mask_checks_many(
        pid, [(image, found, 1, "j1")], kind="mask", annotation_type="segmentation"
    )
    shown = client.get(paths(pid, image)).json()
    assert [(item["id"], item["check"]) for item in shown["masks"]] == [("s1", True)]
    accepted = review(client, pid, image, marked.rev, [{"id": "s1", "action": "accept"}])
    assert accepted.status_code == 200 and accepted.json()["complete"] is False
    undone = client.post(f"{paths(pid, image)}/undo", json={"rev": accepted.json()["rev"]})
    assert undone.status_code == 200 and undone.json()["complete"] is True
    assert client.get(paths(pid, image)).json()["masks"][0]["check"] is True


def test_accept_correct_reject_and_undo_through_the_route(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    image = ids[24]
    suggest(client, pid, image)
    accepted = review(client, pid, image, 0, [{"id": "s2", "action": "accept"}], run="j1")
    assert accepted.status_code == 200
    (made,) = accepted.json()["objects"]
    assert (made["kind"], made["source"], made["from"]["suggestion"]) == ("polygon", "confirmed", "s2")
    assert len(made["points"]) >= 3
    rev = accepted.json()["rev"]
    edited = base64.b64encode(encode_png(block(32, 32, 40, 40))).decode()
    corrected = review(client, pid, image, rev, [{"id": "s1", "action": "correct", "png": edited}])
    assert corrected.status_code == 200 and corrected.json()["objects"][-1]["source"] == "corrected"
    undone = client.post(f"{paths(pid, image)}/undo", json={"rev": corrected.json()["rev"]})
    assert undone.status_code == 200 and len(undone.json()["objects"]) == 1
    rejected = review(client, pid, image, undone.json()["rev"], [{"id": "s1", "action": "reject"}])
    assert rejected.status_code == 200 and [item["kind"] for item in rejected.json()["rejected"]] == ["mask"]
    again = client.get(paths(pid, image)).json()
    assert again["masks"] == [] and again["rejected_masks"] == 1
    forgot = client.post(
        f"{paths(pid, image)}/forget", json={"rev": rejected.json()["rev"], "class_id": "c002"}
    )
    assert forgot.status_code == 200
    assert client.get(paths(pid, image)).json()["rejected_masks"] == 0


def test_one_request_answers_a_whole_image_in_one_write(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    suggest(client, pid, ids[24], kind="region")
    ops = [{"id": "s1", "action": "accept"}]
    done = review(client, pid, ids[24], 0, ops, batch=True)
    assert done.status_code == 200
    assert [(item["source"], item["via"]) for item in done.json()["objects"]] == [
        ("accepted_batch", "batch")
    ] * 2
    assert done.json()["rev"] == 1


def test_an_answer_to_an_older_run_is_refused_with_the_new_one_and_writes_nothing(
    client, tmp_path, make_image
):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    suggest(client, pid, ids[24], run="j1")
    suggest(client, pid, ids[24], run="j2", model=2)
    refused = review(client, pid, ids[24], 0, [{"id": "s1", "action": "accept"}], run="j1")
    assert (refused.status_code, refused.json()["code"]) == (409, "suggestion_changed")
    assert refused.json()["params"]["run"] == "j2"
    assert client.get(f"/api/projects/{pid}{MASKS}/labels/{ids[24]}").json()["objects"] == []


def test_a_bad_answer_is_refused(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    suggest(client, pid, ids[24])
    edit = base64.b64encode(encode_png(block(0, 0, 5, 5))).decode()
    small = base64.b64encode(encode_png(np.ones((5, 5), dtype=bool))).decode()
    cases = [
        ({"id": "s1", "action": "accept", "png": edit}, 422),  # pixels only with a correction
        ({"id": "s1", "action": "correct", "png": "not base64!"}, 422),
        ({"id": "s1", "action": "correct", "png": small}, 422),  # not the size of the image
        ({"id": "s1", "action": "correct"}, 422),  # neither another class nor pixels
        ({"id": "s1", "action": "correct", "class_id": "c999"}, 404),
        ({"id": "s7", "action": "accept"}, 409),
    ]
    for op, status in cases:
        assert review(client, pid, ids[24], 0, [op]).status_code == status, op
    assert client.get(f"/api/projects/{pid}{MASKS}/labels/{ids[24]}").json()["rev"] == 0
    flowers = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    refused = client.post(
        f"/api/projects/{flowers}/types/classification/suggestions/{ids[24]}/review",
        json={"rev": 0, "ops": [{"id": "s1", "action": "correct", "class_id": "c001", "png": edit}]},
    )
    assert refused.status_code in (404, 422)


def scope(pid, name):
    return f"/api/projects/{pid}{MASKS}/suggestions/{name}"


def test_the_summary_sample_and_bound_of_a_scope_of_masks(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    suggest(client, pid, ids[24])
    suggest(client, pid, ids[12])  # kept to measure and unseen: never counted
    found = client.get(scope(pid, "summary")).json()
    assert (found["boxes"], found["images"]) == ({"likely": 1, "uncertain": 1}, {"likely": 1, "uncertain": 1})
    assert found["provides_scores"] is True and found["model"] == 1
    assert found["thresholds"][0] == 0.0 and found["thresholds"] == sorted(found["thresholds"])
    assert len(found["thresholds"]) > 1
    params = {"level": "likely", "n": 5, "seed": 3}
    drawn = client.get(scope(pid, "sample"), params=params).json()
    assert drawn == client.get(scope(pid, "sample"), params=params).json()
    assert "boxes" not in drawn and len(drawn["masks"]) == 1
    assert drawn["masks"][0]["image_id"] == ids[24] and {"id", "kind", "class_id", "bbox"} <= set(
        drawn["masks"][0]
    )
    assert client.get(scope(pid, "bound"), params={"checked": 30}).json()["k"] == 10
    assert client.get(scope(pid, "bound"), params={"checked": 3, "wrong": 4}).status_code == 422
    assert client.get(scope(pid, "summary"), params={"job": 1}).status_code == 422
    flat = f"/api/projects/{pid}/types/nothing/suggestions"
    assert client.get(f"{flat}/summary").status_code == 422


def test_a_version_of_hard_regions_has_no_scores_in_the_summary(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    assert client.get(scope(pid, "summary")).json()["provides_scores"] is None  # no version yet
    train_masks(client, pid, "fake-instance")
    suggest(client, pid, ids[24])
    hard_regions(tmp_path, pid)
    assert client.get(scope(pid, "summary")).json()["provides_scores"] is False


def test_accept_likely_of_a_scope_of_masks_writes_a_batch_that_never_teaches(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    suggest(client, pid, ids[24])
    assert client.post(scope(pid, "accept-likely"), json={"use_as_example": True}).status_code == 422
    assert client.post(scope(pid, "accept-likely"), json={"job": 1}).status_code == 422
    queued = client.post(scope(pid, "accept-likely"), json={})
    assert queued.status_code == 202 and queued.json()["kind"] == "mask_accept_likely"
    client.app.state.scheduler.wait(queued.json()["id"], 60)
    done = client.get(f"/api/jobs/{queued.json()['id']}").json()
    assert done["state"] == "done" and (done["result"]["accepted"], done["result"]["images"]) == (1, 1)
    label = client.get(f"/api/projects/{pid}{MASKS}/labels/{ids[24]}").json()
    assert [item["source"] for item in label["objects"]] == ["accepted_batch"]
    assert [item["id"] for item in client.get(paths(pid, ids[24])).json()["masks"]] == [
        "s1"
    ]  # Uncertain stays
    assert client.get(scope(pid, "summary")).json()["boxes"] == {"likely": 0, "uncertain": 1}


def test_accept_likely_of_a_region_makes_one_object_per_connected_part(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    train_masks(client, pid, "fake-semantic")
    suggest(client, pid, ids[24], kind="region")
    queued = client.post(scope(pid, "accept-likely"), json={})
    client.app.state.scheduler.wait(queued.json()["id"], 60)
    done = client.get(f"/api/jobs/{queued.json()['id']}").json()
    assert (done["result"]["accepted"], done["result"]["images"]) == (1, 1)
    label = client.get(f"/api/projects/{pid}{MASKS}/labels/{ids[24]}").json()
    assert len(label["objects"]) == 2 and {item["source"] for item in label["objects"]} == {"accepted_batch"}


def test_a_suggested_mask_on_a_frame_of_a_video_gives_its_track():
    guess = {"id": "s1", "kind": "mask", "class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "area": 0.04}
    record = LabelRecord("i1", suggestions=({**guess, "score": 0.6, "level": "likely", "track": 2},))
    assert [item.track for item in live_masks(record)] == [2]
