import json
import re

from tests.continuous_learning.web.page_helpers import CATALOG_FILE

from continuous_learning.web.pages import STATIC_DIR


def test_the_handlers_take_their_keys_from_the_catalog_and_every_key_is_used_and_named():
    catalog = CATALOG_FILE.read_text(encoding="utf-8")
    ids = re.findall(r'fixed\("([\w.]+)"', catalog)
    texts = re.findall(r'fixed\("[\w.]+", "[^"]*", "([\w.]+)"', catalog)
    assert len(ids) == len(set(ids)) and len(ids) == len(texts)
    sources = "".join(
        path.read_text(encoding="utf-8") for path in (STATIC_DIR / "js").rglob("*.js") if path != CATALOG_FILE
    )
    for name in ids:
        used = f'"{name}"' in sources or (name.startswith("box.flag_") and "`box.flag_${name}`" in sources)
        assert used, f"{name} is not used by any handler"
    for name in set(re.findall(r'(?:pageKey|keyMatch|keyIs)\("([\w.]+)"', sources)):
        assert name in ids, f"{name} is not in the catalog"
    for lang in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert all(key in words for key in texts), lang
    # no handler of the Label screens writes a key of the catalog again
    for name in ("boxes/box-shortcuts.js", "label/label-wire.js"):
        body = (STATIC_DIR / "js" / "components" / name).read_text(encoding="utf-8")
        assert not re.search(r'event\.code === "Key', body), name
