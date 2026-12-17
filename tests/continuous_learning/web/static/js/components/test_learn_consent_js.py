import re

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts


def test_the_download_consent_dialog_says_how_big_the_download_is():
    """Weights and examples both show the size, in both languages, with no hardware or timing word."""
    panel = read_static("js", "components", "learn-consent.js")
    assert "params.bytes > 0" in panel and 'text("size", { size: formatSize(params.bytes) })' in panel
    assert "export function formatSize(bytes)" in read_static("js", "shell", "format.js")
    for lang in ("pt", "en"):
        for area in ("learn", "example"):
            text = texts(lang)[f"ui.{area}.consent.size"]
            assert "{size}" in text and not re.search(r"GPU|CPU|second|segundo|minut|hour|hora", text)
