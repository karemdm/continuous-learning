# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_screen

MODULE = ("components", "label", "label-session.js")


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


@needs_node
def test_settled_waits_for_every_write_queued_also_those_queued_while_waiting():
    shown = dom_run(
        MODULE,
        """
        const held = [];
        globalThis.fetch = (url, init = {}) => new Promise((done) => held.push(() => done({ ok: true, status: 200, json: async () => ({ rev: 2, class_id: "c1" }), headers: new Headers() })));
        const session = mod.createLabelSession({ projectId: "p1", onSave() {}, onSettled() {} });
        session.remember("a", { rev: 1, classId: null });
        session.remember("b", { rev: 1, classId: null });
        const steps = [];
        session.write("a", "c1").then(() => steps.push("a"));
        const waiting = session.settled().then(() => steps.push("settled"));
        session.write("b", "c1").then(() => steps.push("b"));
        const tick = () => new Promise((done) => setTimeout(done, 5));
        while (steps.length < 3) {
          await tick();
          held.shift()?.();
        }
        await waiting;
        await session.settled();  // nothing queued: at once
        return steps;
        """,
    )
    assert shown == ["a", "b", "settled"]


def test_the_label_screen_drops_a_read_that_a_write_overtook():
    # the screen compares the count around its read; it is wired inside the whole Label screen
    screen = read_label_screen()
    assert "const wrote = s.session.changes();" in screen and "s.session.changes() !== wrote" in screen


@needs_node
def test_redo_makes_again_what_undo_took_back_until_a_new_change():
    shown = dom_run(
        MODULE,
        """
        const sent = [];
        globalThis.fetch = async (url, init = {}) => {
          const body = init.body ? JSON.parse(init.body) : null;
          sent.push([init.method ?? "GET", url, body]);
          const rev = sent.length + 1;
          const classId = init.method === "DELETE" ? null : (body?.class_id ?? (url.includes("/review") ? body.ops[0].class_id : null));
          return { ok: true, status: 200, json: async () => ({ rev, class_id: classId }), headers: new Headers() };
        };
        const session = mod.createLabelSession({ projectId: "p1", onSave() {}, onSettled() {} });
        session.remember("a", { rev: 1, classId: null });
        session.remember("b", { rev: 1, classId: null });
        await session.write("a", "c1");
        await session.undo();
        const before = [session.canUndo(), session.canRedo()];
        const redone = await session.redo();
        const after = [session.canUndo(), session.canRedo(), session.cached("a").classId];
        await session.answer("b", "correct", "c2", "r1");
        await session.undo();
        const undoBody = sent.at(-1)[2];
        const answered = await session.redo();
        await session.undo();
        await session.write("a", "c3");
        return { before, after, undoBody, redone: [redone.imageId, redone.classId], answered: [answered.review, sent.at(-3)[1], sent.at(-3)[2].ops],
          forgot: session.canRedo(), none: await session.redo() };
        """,
    )
    assert shown["before"] == [False, True]
    assert shown["redone"] == ["a", "c1"]
    assert shown["undoBody"]["answer"] == "correct"  # the answer is named: undone even after later undos
    assert shown["after"] == [True, False, "c1"]
    assert shown["answered"] == [
        True,
        "/api/projects/p1/types/classification/suggestions/b/review",
        [{"id": "s1", "action": "correct", "class_id": "c2"}],
    ]
    assert shown["forgot"] is False  # a new change forgets what could be redone
    assert shown["none"] is None


@needs_node
def test_a_batch_accept_is_undone_by_ctrl_z_or_by_its_message_once_and_never_redone():
    shown = dom_run(
        MODULE,
        """
        const sent = [];
        globalThis.fetch = async (url, init = {}) => {
          sent.push([url, init.body ? JSON.parse(init.body) : null]);
          return { ok: true, status: 200, json: async () => ({ undone: 2, skipped: [] }), headers: new Headers() };
        };
        const session = mod.createLabelSession({ projectId: "p1", onSave() {}, onSettled() {} });
        session.remember("a", { rev: 1, classId: null });
        const written = [{ image_id: "a", rev: 2 }, { image_id: "b", rev: 5 }];
        session.keepBatch(written);
        session.drop(["a"]);
        const kept = [session.canUndo(), session.cached("a") === undefined];
        const undone = await session.undo();
        const again = await session.undoBatch(written);  // the Undo of its message after Ctrl + Z: nothing
        session.keepBatch(written);
        const byMessage = await session.undoBatch(written);
        return { kept, undone: [undone.status, undone.undone, undone.batch === written], again,
          byMessage: byMessage.status, sent: sent.map(([url, body]) => [url, body.images.length]),
          redo: session.canRedo(), left: session.canUndo() };
        """,
    )
    assert shown["kept"] == [True, True]
    assert shown["undone"] == ["ok", 2, True] and shown["again"] is None and shown["byMessage"] == "ok"
    assert shown["sent"] == [["/api/projects/p1/types/classification/suggestions/undo-likely", 2]] * 2
    assert shown["redo"] is False and shown["left"] is False  # a batch is never redone


@needs_node
def test_a_check_takes_its_turn_on_the_undo_stack_and_is_taken_back_once():
    shown = dom_run(
        MODULE,
        """
        const sent = [];
        globalThis.fetch = async (url, init = {}) => {
          sent.push(url);
          return { ok: true, status: 200, json: async () => ({ class_id: null, rev: 3 }), headers: new Headers() };
        };
        const session = mod.createLabelSession({ projectId: "p1", onSave() {}, onSettled() {} });
        session.remember("a", { rev: 1, classId: "c1" });
        await session.write("a", "c2");
        const check = { image: { id: "b" }, index: 0 };
        session.keepCheck(check);
        const undone = await session.undo();
        const writes = sent.length;
        session.keepCheck(check);
        return { undone: [undone.status, undone.check === check], writes, taken: session.takeCheck(check),
          again: session.takeCheck(check), left: (await session.undo()).imageId };
        """,
    )
    # the check comes off the stack first, with no write; the class change waits under it
    assert shown["undone"] == ["ok", True] and shown["writes"] == 1
    assert shown["taken"] is True and shown["again"] is False and shown["left"] == "a"


@needs_node
def test_a_set_of_classes_is_sent_whole_with_its_rev_and_undo_and_redo_give_each_set_back():
    shown = dom_run(
        MODULE,
        """
        const sent = [];
        globalThis.fetch = async (url, init = {}) => {
          const body = init.body ? JSON.parse(init.body) : null;
          sent.push([init.method ?? "GET", url.replace("/api/projects/p1/types/classification", ""), body]);
          const classes = init.method === "DELETE" ? [] : (body?.classes ?? []);
          const out = { rev: sent.length + 1, class_id: classes[0] ?? null, complete: init.method === "PUT",
            image_classes: classes.map((id) => ({ class_id: id, source: "human" })) };
          return { ok: true, status: 200, json: async () => out, headers: new Headers() };
        };
        const session = mod.createLabelSession({ projectId: "p1", onSave() {}, onSettled() {} });
        session.remember("a", { rev: 1, classId: null, classes: [], complete: false });
        const first = await session.writeSet("a", ["c1", "c2"], "key");
        const none = await session.writeSet("a", []);
        const undone = await session.undo();
        const cleared = await session.undo();
        const redone = await session.redo();
        return { first: [first.before, first.label.classes], none: none.before, undone: [undone.imageId, undone.classes],
          cleared: cleared.classes, redone: redone.classes, sent,
          same: [mod.sameSet(["a", "b"], ["b", "a"]), mod.sameSet([], null), mod.sameSet(null, null)],
          setOf: [mod.setOfLabel({ classes: [], complete: true }), mod.setOfLabel({ classes: [], complete: false })] };
        """,
    )
    assert shown["first"] == [None, ["c1", "c2"]]
    assert shown["none"] == ["c1", "c2"]
    assert (
        shown["undone"] == ["a", ["c1", "c2"]]
        and shown["cleared"] is None
        and shown["redone"] == ["c1", "c2"]
    )
    assert shown["sent"][0] == ["PUT", "/labels/a/classes", {"classes": ["c1", "c2"], "rev": 1, "via": "key"}]
    assert shown["sent"][1] == ["PUT", "/labels/a/classes", {"classes": [], "rev": 2}]  # none of these
    assert shown["sent"][3][0:2] == ["DELETE", "/labels/a?rev=4"]  # back to no label
    assert shown["same"] == [True, False, True]
    assert shown["setOf"] == [[], None]


@needs_node
def test_a_conflict_without_the_current_label_reads_it_again_instead_of_offering_the_old_rev_again():
    shown = dom_run(
        MODULE,
        """
        const calls = [];
        globalThis.fetch = async (url, init = {}) => {
          const method = init.method ?? "GET";
          calls.push(method);
          if (method === "PUT") return { ok: false, status: 409, json: async () => ({ code: "label_conflict", params: {} }), headers: new Headers() };
          return { ok: true, status: 200, json: async () => ({ rev: 7, class_id: "c2", image_classes: [{ class_id: "c2", source: "human" }] }), headers: new Headers() };
        };
        const session = mod.createLabelSession({ projectId: "p1", onSave() {}, onSettled() {} });
        session.remember("a", { rev: 1, classId: null });
        const outcome = await session.write("a", "c1");
        return { status: outcome.status, classId: outcome.current?.classId, rev: session.cached("a").rev, calls };
        """,
    )
    assert shown == {"status": "conflict", "classId": "c2", "rev": 7, "calls": ["PUT", "GET"]}
