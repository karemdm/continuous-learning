# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "class-rename-many.js")

CLASSES = 'const classes = [{ id: "c0", name: "0", reserved: true }, { id: "c1", name: "1" }, { id: "c2", name: "2" }, { id: "c3", name: "3" }];'


@needs_node
def test_a_pasted_list_names_the_classes_in_order_and_flags_what_the_server_would_refuse():
    shown = dom_run(
        MODULE,
        CLASSES
        + """
        const plan = (text) => mod.planRenames(classes, text);
        const brief = (text) => plan(text).rows.map((row) => [row.name, row.change, row.problem?.code ?? null]);
        return {
          ok: brief("x\\ncat\\ndog\\nbird"),
          blank: brief("\\ncat\\n\\nbird"),
          twice: brief("\\ncat\\nCAT\\nbird"),
          long: brief("\\n" + "a".repeat(200) + "\\ndog\\nbird")[1],
          extra: plan("\\ncat\\ndog\\nbird\\nfish\\n\\n").extra,
        };
        """,
    )
    assert shown["ok"] == [["0", False, None], ["cat", True, None], ["dog", True, None], ["bird", True, None]]
    assert shown["blank"][2] == ["2", False, None] and shown["blank"][3] == ["bird", True, None]
    assert shown["twice"][1][2] == "name_taken" and shown["twice"][2][2] == "name_taken"
    assert shown["long"][2] == "name_too_long"
    assert shown["extra"] == 1


@needs_node
def test_the_dialog_saves_every_changed_class_in_one_request():
    shown = dom_run(
        MODULE,
        """
        const saved = [];
        const seen = [];
        globalThis.fetch = async (url, init = {}) => {
          const body = JSON.parse(init.body);
          seen.push([init.method, String(url), body.names]);
          const items = Object.entries(body.names).map(([id, name]) => ({ id, name }));
          return { ok: true, status: 200, headers: new Headers(), json: async () => items };
        };
        const classes = [{ id: "c1", name: "1" }, { id: "c2", name: "2" }];
        mod.renameManyDialog({ base: "/api/x/classes", classes }, (item) => saved.push(item));
        const field = document.querySelector("#rename-many");
        field.value = "2\\n1";
        field.dispatchEvent(new Event("input"));
        const summary = [...document.querySelectorAll("dialog p")].map((p) => p.textContent).includes("ui.class.rename_many.summary");
        [...document.querySelectorAll("dialog .dialog-foot button")].at(-1).click();
        for (let i = 0; i < 20; i += 1) await tick();
        return { summary, seen, saved: saved.map((item) => item.name), open: document.querySelector("dialog")?.open ?? false };
        """,
    )
    assert shown["seen"] == [["PUT", "/api/x/classes/names", {"c1": "2", "c2": "1"}]]
    assert shown["saved"] == ["2", "1"]
    assert shown["summary"] is True and shown["open"] is False


@needs_node
def test_the_button_is_off_until_a_name_changes_and_only_changed_rows_are_listed():
    shown = dom_run(
        MODULE,
        """
        const classes = [{ id: "c1", name: "1" }, { id: "c2", name: "2" }];
        mod.renameManyDialog({ base: "/api/x/classes", classes }, () => {});
        const button = () => [...document.querySelectorAll("dialog .dialog-foot button")].at(-1);
        const rows = () => document.querySelectorAll(".rename-row").length;
        const field = document.querySelector("#rename-many");
        const start = [button().disabled, rows()];
        field.value = "cat\\n2";
        field.dispatchEvent(new Event("input"));
        const changed = [button().disabled, rows()];
        field.value = "cat\\nCAT";
        field.dispatchEvent(new Event("input"));
        return { start, changed, refused: button().disabled };
        """,
    )
    assert shown["start"] == [True, 0]
    assert shown["changed"] == [False, 1]
    assert shown["refused"] is True
