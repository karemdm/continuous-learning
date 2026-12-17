# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("components", "project-cover.js")

COVER = """
const requests = [];
let answer = { status: 200, body: { items: [] } };
globalThis.fetch = async (url) => {
  requests.push(String(url));
  return { ok: answer.status === 200, status: answer.status, json: async () => answer.body, headers: new Headers() };
};
const drawn = async (images, items, status = 200) => {
  answer = { status, body: status === 200 ? { items: items.map((id) => ({ id })) } : { code: "not_found" } };
  const cover = mod.projectCover({ id: "p1", images });
  const first = [cover.dataset.count, cover.getAttribute("aria-hidden"), cover.querySelectorAll("img").length];
  await tick();
  return { first, count: cover.dataset.count, images: cover.querySelectorAll("img").map((img) => [img.src, img.alt, img.getAttribute("loading")]) };
};
"""


@needs_node
def test_a_project_tile_has_a_cover_of_its_images_or_a_placeholder():
    shown = dom_run(
        MODULE,
        COVER
        + """
        const out = { mosaic: await drawn(9, ["a", "b", "c", "d", "e"]), one: await drawn(2, ["a", "b"]) };
        const asked = requests.length;
        out.none = await drawn(0, ["a"]);
        out.noneAsked = requests.length - asked;
        out.failed = await drawn(3, [], 404);
        out.requests = requests;
        return out;
        """,
    )
    assert shown["mosaic"]["first"] == ["0", "true", 0]
    assert shown["mosaic"]["count"] == "4"
    assert (
        shown["mosaic"]["images"][0] == ["/api/images/a/thumb", "", "lazy"]
        and len(shown["mosaic"]["images"]) == 4
    )
    assert shown["one"]["count"] == "1" and len(shown["one"]["images"]) == 1
    assert shown["none"]["count"] == "0" and shown["noneAsked"] == 0
    assert shown["failed"]["count"] == "0" and shown["failed"]["images"] == []
    assert shown["requests"][0] == "/api/projects/p1/images?limit=4"


def test_the_card_shows_the_cover_and_the_css_lays_out_the_mosaic():
    assert "projectCover(project)," in read_static("js", "components", "project-card.js")
    css = read_static("css", "projects.css")
    assert (
        '.project-cover[data-count="4"] { grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr;' in css
    )
    assert "aspect-ratio: 16 / 9;" in css and ".project-cover { aspect-ratio: 3 / 1; }" in css
