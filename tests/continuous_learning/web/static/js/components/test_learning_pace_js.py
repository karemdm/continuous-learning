import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_pace_card_saves_the_choice_and_names_no_hardware():
    code = read_static("js", "components", "learning-pace.js")
    assert "save({ learning_pace: pace })" in code and "[data-pace-choice]" in code
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        shown = " ".join(texts[f"ui.pace.{key}"] for key in ("label", "balanced", "fastest", "help")).lower()
        assert not any(
            word in shown for word in ("cpu", "core", "thread", "núcleo", "processador", "processor")
        )


def test_the_card_saves_the_time_limit_of_a_job_in_minutes():
    code = read_static("js", "components", "learning-pace.js")
    assert "{ job_max_minutes: minutes }" in code and '"#job-limit"' in code
    assert "settings.job_max_minutes" in code
