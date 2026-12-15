from tests.continuous_learning.web.page_helpers import read_static


def test_the_summary_after_an_edit_is_read_as_before():
    """Issue #1123 shares only the request of the opening; a refresh reads both again."""
    for path in (("boxes", "box-data.js"), ("label", "label-review.js")):
        refresh = read_static("js", "components", *path).split("export async function refreshSummary(s)")[1]
        assert "s.summary = await readSummary(s);" in refresh and "await readReview(s)" in refresh, path
