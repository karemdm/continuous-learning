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
def test_the_dialog_saves_each_changed_class_and_retries_a_name_another_class_still_has():
    shown = dom_run(
        MODULE,
        """
        const saved = [];
        const seen = [];
        let first = true;
        globalThis.fetch = async (url, init = {}) => {
          const body = JSON.parse(init.body);
          seen.push([String(url).split("/").pop(), body.name]);
          if (first) { first = false; return { ok: false, status: 409, headers: new Headers(), json: async () => ({ code: "name_taken", params: {} }) }; }
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ id: String(url).split("/").pop(), ...body }) };
        };
        const classes = [{ id: "c1", name: "1" }, { id: "c2", name: "2" }];
        mod.renameManyDialog({ base: "/api/x/classes", classes }, (item) => saved.push(item));
        const field = document.querySelector("#rename-many");
        field.value = "cat\\ndog";
        field.dispatchEvent(new Event("input"));
        const summary = [...document.querySelectorAll("dialog p")].map((p) => p.textContent).includes("ui.class.rename_many.summary");
        [...document.querySelectorAll("dialog .dialog-foot button")].at(-1).click();
        for (let i = 0; i < 20; i += 1) await tick();
        return { summary, seen, saved: saved.map((item) => item.name), open: document.querySelector("dialog")?.open ?? false };
        """,
    )
    assert shown["saved"] == ["dog", "cat"] and shown["seen"] == [["c1", "cat"], ["c2", "dog"], ["c1", "cat"]]
    assert shown["summary"] is True and shown["open"] is False
