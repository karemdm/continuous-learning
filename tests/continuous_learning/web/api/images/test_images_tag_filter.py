"""Tests of the tag filter of the images list."""

from continuous_learning.web.api.images.images_tag_filter import TAG_TEXT_MAX, TAGS_MAX


def listed(client, pid, query):
    answer = client.get(f"/api/projects/{pid}/images?{query}").json()
    return [item["id"] for item in answer["items"]], answer["total"]


def test_the_list_filters_by_any_or_all_of_the_tags_and_carries_them(client, pid, ids):
    url = f"/api/projects/{pid}/tags/add"
    client.post(url, json={"ids": ids[:2], "tag": "Night"})
    client.post(url, json={"ids": ids[1:], "tag": "blurry"})
    assert listed(client, pid, "tag=night") == (ids[:2], 2)
    assert listed(client, pid, "tag=night&tag=BLURRY") == (ids, 3)
    assert listed(client, pid, "tag=night&tag=blurry&tag_mode=all") == ([ids[1]], 1)
    assert listed(client, pid, "tag=nope") == ([], 0)
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    assert [item["tags"] for item in items] == [["Night"], ["blurry", "Night"], ["blurry"]]


def test_the_tags_compose_with_the_ids(client, pid, ids):
    client.post(f"/api/projects/{pid}/tags/add", json={"ids": ids[:2], "tag": "Night"})
    assert listed(client, pid, f"tag=night&ids={ids[1]},{ids[2]}") == ([ids[1]], 1)


def test_a_wrong_tag_filter_is_refused(client, pid, ids):
    too_many = "&".join(f"tag=t{number}" for number in range(TAGS_MAX + 1))
    for query in (too_many, f"tag={'x' * (TAG_TEXT_MAX + 1)}", "tag=a&tag_mode=some"):
        answer = client.get(f"/api/projects/{pid}/images?{query}")
        assert answer.status_code == 422, query
