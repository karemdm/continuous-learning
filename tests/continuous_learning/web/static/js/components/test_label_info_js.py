from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_info_of_an_anomaly_suggestion_says_what_it_looks_like_and_why():
    info = read_static("js", "components", "label-info.js")
    texts_en = (STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8")
    assert "paintWhy(s, suggestion)" in info
    assert "WHY[`${side}_${level}`]" in info
    for side in ("normal", "abnormal"):
        for level in ("likely", "uncertain"):
            assert f'"ui.learn.why.{side}_{level}"' in texts_en
