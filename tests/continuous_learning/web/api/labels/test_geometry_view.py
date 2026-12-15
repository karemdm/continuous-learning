"""Tests of web.api.labels.geometry_view."""

from continuous_learning.labeling.checks.issues import Limits
from continuous_learning.web.api.labels.geometry_view import shown_issues

WAIT = 10


def test_the_issues_shown_leave_out_the_ignored_objects_unless_asked(client, tmp_path, make_image):
    pid = client.post("/api/projects", json={"name": "Parts"}).json()["id"]
    client.post(f"/api/projects/{pid}/types", json={"type": "detection"})
    bolt = client.post(f"/api/projects/{pid}/types/detection/classes", json={"name": "Bolt"}).json()["id"]
    for number in range(2):
        make_image(tmp_path / "photos" / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(
        f"/api/projects/{pid}/images/import-folder", json={"path": str(tmp_path / "photos")}
    ).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    ids = [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]
    for image_id in ids:
        boxes = [{"class_id": bolt, "bbox": [0.4, 0.4, 0.02, 0.02]}]
        client.put(
            f"/api/projects/{pid}/types/detection/labels/{image_id}/boxes", json={"rev": 0, "boxes": boxes}
        )
    state = client.app.state
    state.geometry_ignores.ignore(pid, "detection", ids[1], "o1")
    where = (pid, "detection")
    shown = shown_issues(state.labels, state.geometry_ignores, where, Limits())
    assert list(shown) == [ids[0]] and [item.issue.kind for item in shown[ids[0]]] == ["tiny"]
    every = shown_issues(state.labels, state.geometry_ignores, where, Limits(), include_ignored=True)
    assert [item.ignored for item in every[ids[1]]] == [True]
    assert list(shown_issues(state.labels, state.geometry_ignores, where, Limits(), only={ids[1]})) == []
