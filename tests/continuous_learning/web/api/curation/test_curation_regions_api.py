"""Tests of the region routes of Curation."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from continuous_learning.data.groups import save_groups
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore

WAIT = 10
PARALLEL = 16
LASSO = {"kind": "lasso", "points": [[-1, -1], [1, -1], [0, 1]]}


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(5):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def regions(client, pid):
    return client.get(f"/api/projects/{pid}/curation/regions").json()


def test_a_region_is_saved_listed_renamed_and_selected_by_its_saved_ids(client, pid, ids):
    url = f"/api/projects/{pid}/curation/regions"
    assert regions(client, pid) == {"layout": None, "next": 1, "regions": [], "selection": None}
    saved = client.post(url, json={"ids": ids[:3], "name": "Left", "shape": LASSO, "layout": "x:pca"})
    assert saved.status_code == 201 and saved.json()["count"] == 3 and saved.json()["fresh"] is False
    rid = saved.json()["id"]
    renamed = client.patch(f"{url}/{rid}", json={"name": "Left side", "color": "#112233"}).json()
    assert (renamed["name"], renamed["color"], renamed["ids"]) == ("Left side", "#112233", ids[:3])
    selection = client.post(f"/api/projects/{pid}/curation/selection", json={"regions": [rid]}).json()
    assert set(selection["ids"]) == set(ids[:3])
    other = client.post(url, json={"ids": ids[2:], "shape": LASSO}).json()["id"]
    both = client.post(f"/api/projects/{pid}/curation/selection", json={"regions": [rid, other]}).json()
    assert set(both["ids"]) == set(ids)  # regions may overlap: the union
    tagged = client.patch(f"{url}/{rid}", json={"tag": "left"}).json()
    assert tagged["tag"] == "left" and regions(client, pid)["regions"][0]["tag"] == "left"
    assert regions(client, pid)["next"] == 3  # the number of the default name of the next region
    assert (
        client.post(f"/api/projects/{pid}/curation/selection", json={"regions": ["r99"]}).status_code == 404
    )
    assert (
        client.post(
            f"/api/projects/{pid}/curation/selection", json={"regions": [rid], "ids": ids}
        ).status_code
        == 422
    )


def test_the_selection_kept_for_images_replaces_the_last_one_and_is_not_listed_as_a_region(client, pid, ids):
    url = f"/api/projects/{pid}/curation/regions/selection"
    client.post(f"/api/projects/{pid}/curation/regions", json={"ids": ids[:1]})
    assert (
        client.put(url, json={"ids": [*ids[:3], "0" * 16]}).json()["count"] == 3
    )  # an unknown id is left out
    kept = client.put(url, json={"ids": ids[3:]}).json()
    listed = regions(client, pid)
    assert [item["id"] for item in listed["regions"]] == ["r1"] and listed["next"] == 2
    assert (kept["id"], listed["selection"]["ids"]) == ("selection", ids[3:])
    shown = client.get(f"/api/projects/{pid}/images", params={"region": "selection"}).json()
    assert [item["id"] for item in shown["items"]] == ids[3:]
    assert client.put(url, json={"ids": ids, "task": 0}).status_code == 422
    assert client.patch(url, json={"name": "x"}).status_code == 404  # not a region of the list
    assert client.delete(url).status_code == 404


def test_an_excluded_or_deleted_image_is_handled_when_the_region_is_read(client, pid, ids):
    url = f"/api/projects/{pid}/curation/regions"
    rid = client.post(url, json={"ids": ids}).json()["id"]
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": [ids[0]]})
    region = regions(client, pid)["regions"][0]
    assert region["count"] == 4 and len(region["ids"]) == 5  # excluded: still held, not counted
    assert region["excluded"] == [ids[0]]  # and listed with its state
    client.request("DELETE", f"/api/projects/{pid}/images", json={"ids": [ids[1]]})
    region = regions(client, pid)["regions"][0]
    assert ids[1] not in region["ids"] and region["id"] == rid


def test_a_delete_can_be_undone_and_touches_nothing_else(client, pid, ids):
    url = f"/api/projects/{pid}/curation/regions"
    rid = client.post(url, json={"ids": ids[:2], "name": "Gone", "shape": LASSO}).json()["id"]
    removed = client.delete(f"{url}/{rid}")
    assert removed.status_code == 200 and removed.json()["name"] == "Gone"
    assert (
        regions(client, pid)["regions"] == []
        and len(client.get(f"/api/projects/{pid}/images").json()["items"]) == 5
    )
    back = client.post(f"{url}/restore", json=removed.json())
    assert back.status_code == 201 and back.json()["id"] == rid and back.json()["ids"] == ids[:2]
    assert client.post(f"{url}/restore", json=removed.json()).status_code == 422
    assert client.delete(f"{url}/r99").status_code == 404


def test_the_fields_are_checked(client, pid, ids):
    url = f"/api/projects/{pid}/curation/regions"
    assert client.post(url, json={"ids": ids, "name": " "}).status_code == 422
    assert client.post(url, json={"ids": ids, "color": "red"}).status_code == 422
    assert (
        client.post(url, json={"ids": ids, "shape": {"kind": "box", "points": [[0, 0]]}}).status_code == 422
    )
    assert client.post(url, json={}).status_code == 422
    hidden = client.post(url, json={"ids": ids, "name": "a\u202eb"})
    assert (hidden.status_code, hidden.json()["code"]) == (422, "hidden_character")
    assert client.patch(f"{url}/r99", json={"name": "x"}).status_code == 404


def test_an_edit_or_a_restore_keeps_only_the_images_of_the_project_and_a_real_layout(client, pid, ids):
    url = f"/api/projects/{pid}/curation/regions"
    rid = client.post(url, json={"ids": ids[:2], "shape": LASSO}).json()["id"]
    edited = client.patch(f"{url}/{rid}", json={"ids": [ids[3], "zzz"], "layout": "k3:umap"})
    assert edited.json()["ids"] == [ids[3]] and edited.json()["layout"] == "k3:umap"
    assert client.patch(f"{url}/{rid}", json={"layout": "evil"}).status_code == 422
    removed = client.delete(f"{url}/{rid}").json()
    back = client.post(f"{url}/restore", json={**removed, "ids": [ids[1], "zzz", 7]})
    assert back.status_code == 201 and back.json()["ids"] == [ids[1]]
    assert client.post(f"{url}/restore", json={**removed, "id": "r9", "layout": "evil"}).status_code == 422


def test_a_region_takes_more_images_than_one_action_call_takes(client, pid, ids):
    url = f"/api/projects/{pid}/curation/regions"
    many = ids + [f"gone{number}" for number in range(10_001)]  # an image no longer listed drops out
    saved = client.post(url, json={"ids": many, "shape": LASSO})
    assert saved.status_code == 201 and saved.json()["ids"] == ids
    changed = client.patch(f"{url}/{saved.json()['id']}", json={"ids": many, "shape": LASSO})
    assert changed.status_code == 200 and changed.json()["ids"] == ids


def test_a_region_knows_whether_it_was_drawn_on_the_layout_of_now(client, pid, ids):
    vectors = np.eye(5, dtype=np.float32)
    EmbeddingStore(client.app.state.workspace.root, "fp1").add(ids, vectors)
    save_groups(client.app.state.images.projects.path_of(pid), "fp1", 0.95, {item: item for item in ids})
    layout = regions(client, pid)["layout"]
    assert layout is not None and layout.endswith(":pca")
    url = f"/api/projects/{pid}/curation/regions"
    fresh = client.post(url, json={"ids": ids, "layout": layout}).json()
    stale = client.post(url, json={"ids": ids, "layout": "other:umap"}).json()
    assert fresh["fresh"] is True and stale["fresh"] is False
    redrawn = client.patch(f"{url}/{stale['id']}", json={"shape": LASSO, "layout": layout}).json()
    assert redrawn["fresh"] is True


def test_regions_saved_in_parallel_are_all_kept_with_their_own_ids(client, pid, ids):
    url = f"/api/projects/{pid}/curation/regions"
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        answers = list(pool.map(lambda _: client.post(url, json={"ids": ids[:1]}), range(PARALLEL)))
    assert all(answer.status_code == 201 for answer in answers)
    saved = regions(client, pid)["regions"]
    assert len(saved) == PARALLEL and len({item["id"] for item in saved}) == PARALLEL
