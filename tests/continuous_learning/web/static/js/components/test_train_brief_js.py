from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts


@needs_node
def test_train_starts_short_only_on_a_first_learning_until_the_chooser_was_opened():
    expression = """(() => {
        const kept = new Map();
        const storage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, text) => kept.set(k, text) };
        globalThis.window = { localStorage: storage };
        const first = startsBrief("p0001", [], {});
        const learned = startsBrief("p0001", [{ number: 1 }], {});
        const linked = startsBrief("p0001", [], { network: "cls-dinov2" });
        storage.setItem("cl.train_chooser_p0001", "1");
        return [first, learned, linked, startsBrief("p0001", [], {}), startsBrief("p0002", [], {})];
    })()"""
    assert node_json(("components", "train-brief.js"), "startsBrief", expression) == [
        True,
        False,
        False,
        False,
        True,
    ]


@needs_node
def test_the_short_start_names_the_network_and_its_size():
    expression = """(() => {
        const variants = [{ id: "s", label: "ViT-S/14" }];
        const families = [{ id: "cls-dinov2", name: { en: "DINOv2 memory" }, variants }];
        const family = families[0];
        return [briefText({ family, variant: "s", families, examples: "40 examples", recommended: true }),
            briefText({ family, variant: "x", families, examples: "40 examples", recommended: false })];
    })()"""
    found = node_json(("components", "train-brief.js"), "briefText", expression)
    # the texts are not loaded in Node: the key comes back as it is
    assert found == ["ui.models.train.brief.recommended", "ui.models.train.brief.text"]


def test_the_short_start_hides_the_chooser_and_its_words_name_the_network():
    # the stylesheet and the text files: no runtime equivalent in Node (test_train_panel_js runs the panel)
    css = read_static("css", "models.css")
    assert ".train-layout.is-brief > .picker { display: none; }" in css
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("recommended", "text"):
            assert "{examples}" in words[f"ui.models.train.brief.{key}"]
            assert "{network}" in words[f"ui.models.train.brief.{key}"]
        assert words["ui.models.train.brief.other"]


@needs_node
def test_the_short_start_explains_the_network_and_its_size_on_hover():
    expression = """(() => {
        const variants = [{ id: "s", label: "ViT-S/14" }];
        const families = [{ id: "cls-dinov2", summary: { en: "Learns from a few examples." }, variants }];
        const help = (family) => briefHelp({ family, variant: "s", families });
        return [help(families[0]), help(null)];
    })()"""
    found = node_json(("components", "train-brief.js"), "briefHelp", expression)
    assert found == ["Learns from a few examples. ui.models.train.brief.size_help", ""]
