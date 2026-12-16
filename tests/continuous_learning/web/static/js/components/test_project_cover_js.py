from tests.continuous_learning.web.page_helpers import read_static


def test_a_project_tile_has_a_cover_of_its_images_or_a_placeholder():
    cover = read_static("js", "components", "project-cover.js")
    # a placeholder at once; the first four images as a 2x2 mosaic, or one image when there are fewer
    assert (
        'el("div", { class: "project-cover", "aria-hidden": "true", "data-count": "0" }, icon("image"))'
        in cover
    )
    assert "/api/projects/${projectId}/images?limit=${MOSAIC}" in cover
    assert "items.length >= MOSAIC ? items.slice(0, MOSAIC) : items.slice(0, 1)" in cover
    assert 'src: `/api/images/${item.id}/thumb`, alt: "", loading: "lazy"' in cover
    # a project with no image reads nothing; a failure keeps the placeholder
    assert "if ((project.images ?? 0) > 0) {" in cover and "error instanceof ApiError" in cover
    card = read_static("js", "components", "project-card.js")
    assert "projectCover(project)," in card
    css = read_static("css", "projects.css")
    assert (
        '.project-cover[data-count="4"] { grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr;' in css
    )
    assert "aspect-ratio: 16 / 9;" in css and ".project-cover { aspect-ratio: 3 / 1; }" in css
