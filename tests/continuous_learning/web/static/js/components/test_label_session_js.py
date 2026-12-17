# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_screen

MODULE = ("components", "label-session.js")


@needs_node
def test_a_read_that_began_before_a_write_does_not_undo_the_label_of_the_last_image():
    """Keys pressed fast: a stale read of the next image showed it as unlabeled."""
    shown = dom_run(
        MODULE,
        """
        const held = [];
        globalThis.fetch = (url, init = {}) => {
          const reply = (body) => ({ ok: true, status: 200, json: async () => body, headers: new Headers() });
          if ((init.method ?? "GET") === "GET") return new Promise((done) => held.push(() => done(reply({ rev: 1, class_id: null }))));
          return Promise.resolve(reply({ rev: 2, class_id: "c1" }));
        };
        const session = mod.createLabelSession({ projectId: "p1", onSave() {}, onSettled() {} });
        session.remember("a", { rev: 1, classId: null });
        const reading = session.load("a");  // the read of the image starts
        const before = session.changes();
        await session.write("a", "c1");  // the key writes the label meanwhile
        held.shift()();  // the read ends with the old label
        const read = await reading;
        const stale = [read.classId, session.cached("a").classId, session.cached("a").rev];
        const fresh = session.load("b");
        held.shift()();
        await fresh;
        return { counted: session.changes() - before, stale, fresh: session.cached("b")?.rev ?? null };
        """,
    )
    assert shown["counted"] == 1
    assert shown["stale"] == [None, "c1", 2]  # the write keeps its label and rev
    assert shown["fresh"] == 1  # a read with no write meanwhile is kept


def test_the_label_screen_drops_a_read_that_a_write_overtook():
    # the screen compares the count around its read; it is wired inside the whole Label screen
    screen = read_label_screen()
    assert "const wrote = s.session.changes();" in screen and "s.session.changes() !== wrote" in screen
