# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node


@needs_node
def test_ids_go_to_the_server_in_pieces_the_api_takes_and_every_answer_is_gathered():
    shown = dom_run(
        ("components", "selected-images.js"),
        """
        const ids = Array.from({ length: 25_000 }, (_, at) => `i${at}`);
        const sizes = [];
        const done = await mod.sendInPieces(ids, async (piece) => { sizes.push(piece.length); return piece.slice(0, 1); });
        const answers = await mod.answersInPieces(ids, async (piece) => ({ size: piece.length }));
        return { sizes, done, answers, none: await mod.sendInPieces([], async (piece) => piece) };
        """,
    )
    assert shown["sizes"] == [10_000, 10_000, 5_000]
    assert shown["done"] == ["i0", "i10000", "i20000"]
    assert shown["answers"] == [{"size": 10_000}, {"size": 10_000}, {"size": 5_000}]
    assert shown["none"] == []


@needs_node
def test_a_smaller_piece_can_be_asked_for_and_each_piece_reports_the_ids_sent_so_far():
    shown = dom_run(
        ("components", "selected-images.js"),
        """
        const sent = [];
        await mod.answersInPieces(Array.from({ length: 1_100 }, (_, at) => `i${at}`), async () => null, { size: 500, onPiece: (count) => sent.push(count) });
        return sent;
        """,
    )
    assert shown == [500, 1_000, 1_100]


@needs_node
def test_a_selection_that_cannot_be_read_says_so_and_gives_nothing():
    shown = dom_run(
        ("components", "selected-images.js"),
        """
        const region = document.createElement("div");
        region.id = "toasts";
        document.body.append(region);
        const images = await mod.readSelectedImages({ readSelected: async () => null });
        return { images, toast: region.textContent };
        """,
    )
    assert shown["images"] is None
    assert shown["toast"] != ""
