"""App settings headings follow the scale, and Caches sits above the caches it groups (#1206).

The parts of "Components and caches" (the environment, the components, Caches) are h3 with the base h3 style;
each cache inside Caches is an h4. No rule of the storage card gives a heading a weight or size of its own.
"""

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web" / "static"


def test_each_cache_is_one_level_under_caches():
    card = (STATIC / "js" / "components" / "storage-card.js").read_text(encoding="utf-8")
    assert re.search(r'el\("h3", \{ class: "storage-section", text: t\("ui.storage.caches.title"\)', card)
    for key in ("ui.storage.embeddings.title", "ui.storage.weights.title", "ui.storage.kind.${kind}.title"):
        line = next(text for text in card.splitlines() if key in text and "storage-head" in text)
        assert 'el("h4"' in line, line


def test_the_headings_have_no_weight_of_their_own():
    css = (STATIC / "css" / "app.css").read_text(encoding="utf-8")
    section = re.search(r"\.storage-section \{([^}]*)\}", css)
    assert section and "font-" not in section.group(1)
    assert ".storage-head h3" not in css
    head = re.search(r"\.storage-head h4 \{([^}]*)\}", css)
    assert head and "var(--weight-strong)" in head.group(1)
