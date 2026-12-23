import json
import re

from tests.continuous_learning.web.page_helpers import (
    read_box_screen,
    read_component,
    read_data_page,
    read_label_css,
    read_label_screen,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR


def test_the_label_page_registers_every_shortcut_it_documents():
    script = read_label_screen()
    described = set(re.findall(r't\("(ui\.label\.keys\.[a-z_]+)"\)', script))
    expected = {
        "pick",
        "toggle",
        "none",
        "recent",
        "previous",
        "next",
        "first",
        "last",
        "clear",
        "undo",
        "search",
        "zoom_in",
        "zoom_out",
        "fit",
        "type",
        "accept",
        "accept_likely",
        "confirm",
    }
    assert {key.rsplit(".", 1)[1] for key in described} == expected
    assert "registerScopedHotkeys(" in script


def test_an_empty_list_clears_the_image_and_offers_one_button_in_label_and_data():
    screen = read_label_screen()
    assert (
        "canvas.clear();" in screen
        and '#label-save").hidden = !image' in screen
        and '#label-picker-host").inert = !image' in screen
    )
    assert "emptyList(" in screen and "emptyList(" in read_data_page()
    words = read_static("js", "components", "review", "review-empty.js")
    for key in (
        "ui.review.empty.no_model",
        "ui.review.empty.done",
        "ui.label.empty.labeled",
        "ui.label.empty.unlabeled",
    ):
        assert key in words
    assert "library-nomatch-action" in read_data_page()


def test_the_label_calls_use_the_routes_of_the_classification_type():
    for name in ("label-screen.js", "label/label-session.js"):
        script = read_component(name)
        assert "/labels/" in script
        assert not re.search(r"/api/projects/\$\{[a-zA-Z.]+\}/(labels|classes)", script), name


def test_reject_is_not_offered_on_a_dont_know_and_the_key_does_nothing_there():
    screen = read_label_screen()
    assert (
        'guessed ? el("button", { type: "button", class: "btn btn-secondary", text: t("ui.review.rej'
        in screen
    )
    reject = screen[screen.index("function canReject(s) {") :]
    assert "return hasSuggestion(s) && s.openSuggestion.level !== DONT_KNOW;" in reject[: reject.index("}")]


def test_the_end_of_list_note_of_label_is_written_again_when_the_counts_change():
    screen = read_label_screen()
    assert "s.endNote = false;" in screen and "function showEnd(s) {" in screen
    refresh = screen[screen.index("async function refreshSummary(s)") :]
    refresh = refresh[: refresh.index("s.learn.refresh();")]
    assert "if (s.endNote) {" in refresh and "showEnd(s);" in refresh
    assert "s.endNote = false;" in screen[screen.index("function showNote(") :][:200]


def test_label_has_the_task_and_job_selects_and_opens_where_the_person_left_it():
    screen = read_label_screen()
    assert "createScopeBar({ projectId: s.project.id" in screen and "function changeScope(s, next)" in screen
    assert "label_scope_${s.project.id}" in screen and "window.location.replace(sectionHref(" in screen
    assert "reopenScope(s, s.requested !== null)" in screen  # a task that is gone or done is not opened again
    css = read_label_css()
    assert ".label-scope-host .scope-bar" in css and ".label-scope-host[hidden]" in css


def test_the_image_navigation_is_one_cluster_with_first_last_and_a_position_field(client):
    """|< < [3 / 15] > >| in one cluster, Home and End as shortcuts, nothing in the More menu."""
    page = client.get("/").text
    cluster = page[page.index('<div class="label-goto-cluster"') : page.index('id="label-zoom-out"')]
    order = [
        'id="label-first"',
        'id="label-prev"',
        'id="label-goto"',
        'id="label-goto-total"',
        'id="label-next"',
    ]
    positions = [cluster.index(name) for name in [*order, 'id="label-last"']]
    assert positions == sorted(positions)
    for key in ("ui.label.first", "ui.label.last", "ui.label.goto"):
        assert f'data-i18n-aria-label="{key}"' in cluster and f'data-i18n-title="{key}"' in cluster
    assert 'inputmode="numeric"' in cluster
    for screen in (read_label_screen(), read_box_screen()):
        assert 'pageKey("label.first")' in screen and "s.queue.goTo(0)" in screen
        assert 'pageKey("label.last")' in screen and "s.queue.goTo(Infinity)" in screen
        assert "wireGoto(" in screen and "paintGoto(" in screen
    queue = read_static("js", "components", "label", "label-queue.js")
    assert "goTo: (index) => goTo(s, index)," in queue
    assert "const target = Math.max(0, Math.min(index, s.total - 1));" in queue
    assert "if (s.loading && s.reading) {" in queue  # First and Last wait for the page being read
    css = read_label_css()
    assert (
        ".label-toolbar > .label-goto-cluster { order: 0; flex: 1 0 100%; justify-content: space-between; }"
        in css
    )
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert texts["ui.label.first"].endswith("(Home)") and texts["ui.label.last"].endswith("(End)")
        assert "Enter" in texts["ui.label.goto"]


def test_the_answers_are_buttons_of_the_normal_size_and_the_everything_link_is_a_ghost_button():
    screen = read_label_screen()
    answers = screen[screen.index("ui.review.accept") - 200 : screen.index("ui.review.reject") + 200]
    assert "btn-sm" not in answers
    review_filter = read_static("js", "components", "review", "review-filter.js")
    assert "btn btn-ghost btn-sm review-everything" in review_filter


def test_the_label_screen_puts_its_toasts_over_the_side_panel_and_the_queue_total_is_written_again():
    """The Undo message is anchored here too and a restored row quotes the total."""
    assert 'anchorToasts(q(s, ".label-toolbar"), s.signal, q(s, ".label-classes"))' in read_label_screen()
    queue = read_static("js", "components", "label", "label-queue.js")
    assert queue.index("s.total += 1;") < queue.index("s.list.insertBefore(buildBox(s, image, at)")


def test_the_strip_of_a_suggestion_drops_the_no_label_sentence_to_give_room_to_the_chip_and_the_note():
    # at 900 px the sentence took the room and the chip and the rejection note were cut
    screen = read_label_screen()
    parts = (
        "strip(s, guess, guessed), answerButtons(s, guessed), setDrops(s, guess), "
        "rejectedLine(s, guess, guessed)"
    )
    assert parts in screen
    assert '[el("span", { class: "current-state", text: t(s.project.type === ANOMALY' in screen
