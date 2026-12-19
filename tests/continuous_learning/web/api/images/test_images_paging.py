from types import SimpleNamespace

from continuous_learning.web.api.images.images_paging import PageQuery, page_query, start_of

WAIT = 10
IDS = [f"i{number}" for number in range(10)]


def read(offset, limit):
    page = [(SimpleNamespace(id=image_id), None) for image_id in IDS[offset : offset + limit]]
    return len(IDS), page


def test_the_page_starts_at_the_offset_without_an_image_to_open():
    assert page_query() == PageQuery(0, 200, None)
    assert start_of(read, PageQuery(6, 3, None)) == 6


def test_the_page_around_an_image_starts_the_offset_before_it_and_never_before_the_list():
    assert start_of(read, PageQuery(2, 3, "i7")) == 5
    assert start_of(read, PageQuery(4, 3, "i1")) == 0


def test_an_image_that_does_not_match_gives_the_first_page():
    assert start_of(read, PageQuery(2, 3, "nope")) == 0


def test_the_list_route_gives_the_page_around_an_image(client, tmp_path, make_image):
    for number in range(6):
        make_image(tmp_path / "photos" / f"{number}.jpg", seed=number)
    pid = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    job = client.post(
        f"/api/projects/{pid}/images/import-folder", json={"path": str(tmp_path / "photos")}
    ).json()
    client.app.state.scheduler.wait(job["id"], WAIT)
    ids = [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]
    page = client.get(
        f"/api/projects/{pid}/images", params={"around": ids[4], "offset": 1, "limit": 2}
    ).json()
    assert (page["offset"], [item["id"] for item in page["items"]]) == (3, ids[3:5])
    filtered = client.get(f"/api/projects/{pid}/images", params={"around": ids[4], "state": "labeled"}).json()
    assert (filtered["offset"], filtered["items"]) == (0, [])
