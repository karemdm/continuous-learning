from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts


def test_cancelling_a_job_says_so_at_once_and_keeps_the_button_off_until_it_ends():
    """The download, the comparison and the measure show "Cancelling..." right after Cancel (#1144)."""
    dialog = read_static("js", "components", "example-dialog.js")
    assert (
        "showCancelling(text, bar, dialog);" in dialog
        and 'text.textContent = t("ui.example.progress.cancelling")' in dialog
    )
    assert "new Promise((done) => { ended = () => done(false); })" in dialog  # the button stays disabled
    assert "workingStrip(run.job, () => cancelCompare(s, run), true)" in read_static(
        "js", "components", "compare-panel.js"
    )
    assert "ui.evaluate.box.measure_cancelling" in read_static("js", "components", "measure-again.js")
    for lang in ("pt", "en"):
        for key in ("ui.example.progress", "ui.models.compare", "ui.evaluate.box.measure"):
            assert texts(lang)[f"{key}_cancelling" if key.endswith("measure") else f"{key}.cancelling"]
