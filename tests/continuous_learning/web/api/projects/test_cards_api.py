from continuous_learning.web.api.projects import cards_api

WAIT = 10


def test_the_cards_give_types_images_and_references_in_one_answer(client, tmp_path, make_image):
    pid = client.post("/api/projects", json={"name": "Tiles"}).json()["id"]
    empty = client.post("/api/projects", json={"name": "Empty"}).json()["id"]
    folder = tmp_path / "photos"
    for number in range(3):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    cards = {item["id"]: item for item in client.get("/api/project-cards").json()["projects"]}
    assert cards[pid]["images"] == 3
    assert cards[pid]["references"] == 0
    types = client.get(f"/api/projects/{pid}/types").json()["types"]
    kept = ("id", "label", "masks", "trains", "available", "classes", "labeled")
    assert cards[pid]["type_list"] == [{key: item[key] for key in kept} for item in types]
    assert cards[pid]["name"] == "Tiles"
    assert cards[empty]["images"] == 0


def test_a_project_that_cannot_be_read_keeps_its_row(client, monkeypatch):
    pid = client.post("/api/projects", json={"name": "Tiles"}).json()["id"]
    monkeypatch.setattr(cards_api, "kind_out", broken)
    card = client.get("/api/project-cards").json()["projects"][0]
    assert card["id"] == pid
    assert card["type_list"] == []
    assert card["images"] is None


def broken(annotation_type):
    """Fail as a damaged file does."""
    raise cards_api.AppError("damaged_file")
