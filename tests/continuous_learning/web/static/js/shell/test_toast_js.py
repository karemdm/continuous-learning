from tests.continuous_learning.web.page_helpers import read_box_screen, read_component, read_static


def test_a_review_answer_replaces_the_toast_of_the_one_before():
    toast = read_static("js", "shell", "toast.js")
    assert 'querySelectorAll(`.toast[data-group="${group}"]`)' in toast
    for name in ("box-review.js", "label-screen.js"):
        assert 'group: "review-answer"' in read_component(name)


def test_on_a_phone_the_toasts_stay_above_the_answers_of_a_review():
    toast = read_static("js", "shell", "toast.js")
    assert 'const ANSWER_ROW = ".label-current:has(.answer-buttons)";' in toast
    assert '"--toast-lift"' in toast and 'document.addEventListener("scroll", place' in toast
    assert 'removeProperty("--toast-lift")' in toast
    assert "inset-block-end: var(--toast-lift, 4.5rem)" in read_static("css", "shell.css")


def test_an_undo_toast_goes_away_with_its_screen():
    toast = read_static("js", "shell", "toast.js")
    main = read_static("js", "main.js")
    assert "export function dismissActionToasts()" in toast and "WITH_ACTION" in toast
    assert "dismissActionToasts();" in main and "screenOf(window.location.hash)" in main


def test_the_toasts_of_an_image_close_when_another_image_opens():
    # issue #685: the answers and the "all answered" sentence of the previous image stayed over the next one
    toast = read_static("js", "shell", "toast.js")
    screen = read_box_screen()
    review = read_component("box-review.js")
    assert "export function dismissToastGroups(groups)" in toast
    assert "dismissToastGroups(IMAGE_TOAST_GROUPS)" in screen
    assert 'IMAGE_TOAST_GROUPS = ["review-answer", "review-notice", "complete-pending"]' in screen
    assert 'notice: { group: "review-notice" }' in review and 'kind: "warn", ...s.shape.notice' in review
