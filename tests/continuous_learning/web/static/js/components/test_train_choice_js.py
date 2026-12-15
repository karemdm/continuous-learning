from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_the_header_learn_sends_and_names_the_family_and_size_kept_from_train():
    expression = """(() => {
        const kept = new Map();
        const storage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, text) => kept.set(k, text) };
        globalThis.window = { localStorage: storage };
        const variants = [{ id: "vits14", label: "ViT-S/14" }, { id: "vitb14", label: "ViT-B/14" }];
        const both = { cpu: { variant: "vits14" }, cuda: { variant: "vits14" } };
        const family = (id, name, recommended) => (
            { id, functionality: "anomaly", name: { en: name }, recommended_for: recommended, defaults: both,
              variants }
        );
        const families = [family("ano-anomalydino", "AnomalyDINO", ["cpu"]),
            family("ano-dinomaly", "Dinomaly", [])];
        const panel = { getOptions: null, projectId: "p0001", type: "anomaly", families };
        const named = () => learnModelName(families, "anomaly", readTrainChoice("p0001", "anomaly"));
        const before = [panelOptions(panel), named()];
        const chosen = { family: "ano-dinomaly", variant: "vitb14", params: { steps: 800 } };
        saveTrainChoice("p0001", "anomaly", chosen);
        saveTrainChoice("p0001", "segmentation", { family: "sem-memory-dense", variant: "s" });
        const after = [panelOptions(panel), named()];
        const gone = panelOptions({ ...panel, families: families.slice(0, 1) });
        const train = panelOptions({ ...panel, getOptions: () => ({ family: "ano-musc" }) });
        return [before, after, gone, train, readTrainChoice("p0001", "segmentation")];
    })()"""
    names = "learnModelName, panelOptions, readTrainChoice, saveTrainChoice"
    before, after, gone, train, other = node_json(("components", "train-choice.js"), names, expression)
    assert before == [{}, {"name": "AnomalyDINO · ViT-S/14", "chosen": False}]
    assert after == [
        {"family": "ano-dinomaly", "variant": "vitb14"},
        {"name": "Dinomaly · ViT-B/14", "chosen": True},
    ]
    assert gone == {} and train == {"family": "ano-musc"} and other is None
    panel = read_static("js", "components", "learn-panel.js")
    assert "getOptions = null" in panel and "s.getOptions()" not in panel and "modelNote(s)" in panel
    train_panel = read_static("js", "components", "train-panel.js")
    assert "saveTrainChoice(s.project.id, s.project.type, s.picker.choice())" in train_panel
    assert "query: startQuery(s.project)" in train_panel
