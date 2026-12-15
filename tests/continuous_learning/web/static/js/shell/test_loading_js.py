import re

from tests.continuous_learning.web.page_helpers import read_static


def test_every_page_draws_its_loading_shape_after_150_ms_and_offers_a_retry_after_8_s(client):
    loading = read_static("js", "shell", "loading.js")
    assert "SHOW_AFTER_MS = 150" in loading and "SLOW_AFTER_MS = 8000" in loading
    assert "ui.loading.slow" in loading and "ui.retry" in loading
    for page, shape in (("data", "tiles"), ("label", "stage"), ("evaluate", "cards"), ("models", "rows")):
        assert f'"{shape}"' in read_static("js", "pages", f"{page}.js")
    # a page that was just drawn empty shows its shape at once, so it is never a title on a blank page (#1151)
    assert "delay = SHOW_AFTER_MS" in loading and "if (delay <= 0) {" in loading
    for page in ("data", "label", "evaluate", "models", "project"):
        assert re.search(r"startLoading\(.*, 0\);", read_static("js", "pages", f"{page}.js")), page
    page = client.get("/").text
    for name in ("data", "label", "evaluate"):
        assert f'<div class="loading-host" id="{name}-loading"></div>' in page
    assert "models-loading" not in page
