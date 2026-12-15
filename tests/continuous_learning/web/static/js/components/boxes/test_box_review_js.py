from tests.continuous_learning.web.page_helpers import read_box_screen, read_component, read_shapes_group


def test_two_fast_undos_of_a_review_answer_send_one_request_and_the_second_finds_nothing_to_undo():
    """The second Ctrl+Z sent a revision the first was changing: a false "another person" conflict (#915)."""
    boxes = read_component("box-review.js")
    masks = read_shapes_group("review")
    for script, signature, end, held in (
        (boxes, "async function undo(s, id)", "\n}\n", "s."),
        (masks, "async function undo(s, id)", "\n}\n", "s."),
    ):
        body = script[script.index(signature) :]
        body = body[: body.index(end)]
        assert body.index(f"{held}undoable.delete(id);") < body.index(f"await ({held}chains.get(id)"), (
            signature
        )
        assert body.count(f"{held}undoable.delete(id)") == 1 and f"{held}undoable.add(id);" in body, signature


def test_a_moved_suggestion_keeps_its_place_and_delete_rejects_a_suggestion():
    # issue #627: selecting another suggestion put a moved one back, and Delete did nothing on a suggestion
    review = read_component("box-review.js")
    select = review[review.index("export function select(s, id, say = false) {") :]
    select = select[: select.index("\n}\n")]
    assert "edits.delete" not in select and "s.editing = id !== null && s.edits.has(id);" in select
    assert "pressTarget(under, s.selectedId)" in review and "clickTarget(was.under, was.before)" in review
    screen = read_box_screen()
    assert (
        "handler: () => deleteSelection(s) }" in screen
        and 'addEventListener("click", () => deleteSelection(s))' in screen
    )
    remove = screen[screen.index("export function deleteSelection(s) {") :]
    remove = remove[: remove.index("\n}\n")]
    assert "s.editor.deleteSelected()" in remove and "answerSuggestion(s, true)" in remove
    assert 's.q("#label-clear").disabled = box === null && !s.review.active();' in screen
    editor = read_component("box-editor.js")
    assert "pressTarget(under, s.selectedId)" in editor and "clickTarget(done.under, done.before)" in editor
