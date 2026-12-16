from tests.continuous_learning.web.page_helpers import needs_node, node_run

MODULE = ("shell", "search.js")

CLASSES = (
    '[{ name: "Sem defeito" }, { name: "Irregulár" }, { name: "Côco" }, { name: "Defeito grande" },'
    ' { name: "Cocktail" }, { name: "Muito  irregular" }]'
)


@needs_node
def test_normalize_drops_accents_case_and_extra_spaces():
    seen = node_run(
        MODULE,
        """
return [
  mod.normalize("Côco"), mod.normalize("  Sem   DEFEITO "), mod.normalize("Ação"), mod.normalize(""),
];
""",
    )
    assert seen == ["coco", "sem defeito", "acao", ""]


@needs_node
def test_an_empty_query_keeps_every_class_in_order():
    seen = node_run(
        MODULE,
        f"""
const items = {CLASSES};
const all = mod.searchByName(items, "");
const blank = mod.searchByName(items, "   ");
return {{ same: all === items, blank: blank.map((item) => item.name) }};
""",
    )
    assert seen["same"] is True
    assert seen["blank"][0] == "Sem defeito"
    assert len(seen["blank"]) == 6


@needs_node
def test_accents_and_case_are_ignored_in_both_the_name_and_the_text():
    seen = node_run(
        MODULE,
        f"""
const items = {CLASSES};
const names = (query) => mod.searchByName(items, query).map((item) => item.name);
return {{ irregular: names("irregular"), accent: names("IRREGULÁR"), coco: names("co") }};
""",
    )
    assert seen["irregular"] == ["Irregulár", "Muito  irregular"]
    assert seen["accent"] == ["Irregulár", "Muito  irregular"]
    assert seen["coco"] == ["Côco", "Cocktail"]


@needs_node
def test_names_starting_with_the_text_come_first_then_words_then_the_rest_in_order():
    seen = node_run(
        MODULE,
        """
const items = [
  { name: "Scratched defect" }, { name: "Defect" }, { name: "No defects at all" }, { name: "Undefective" },
  { name: "Deformed" },
];
return mod.searchByName(items, "def").map((item) => item.name);
""",
    )
    assert seen == ["Defect", "Deformed", "Scratched defect", "No defects at all", "Undefective"]


@needs_node
def test_nothing_matching_gives_an_empty_list_and_the_items_are_not_changed():
    seen = node_run(
        MODULE,
        f"""
const items = {CLASSES};
const none = mod.searchByName(items, "zzz");
return {{ none, count: items.length, first: items[0].name }};
""",
    )
    assert seen == {"none": [], "count": 6, "first": "Sem defeito"}
