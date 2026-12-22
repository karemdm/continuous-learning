# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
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
        const lacking = { status: "needs_extra", extra: "x", missing: ["m"] };
        const removed = families.map((f) => (f.id === "ano-dinomaly" ? { ...f, ...lacking } : f));
        const lost = [panelOptions({ ...panel, families: removed }),
            learnModelName(removed, "anomaly", chosen)];
        const none = families.map((f) => ({ ...f, ...lacking }));
        const install = [panelOptions({ ...panel, families: none }),
            familyToInstall({ ...panel, families: none })?.id];
        saveTrainChoice("p0001", "anomaly", { family: "ano-anomalydino" });
        const bare = families.map((f) => (f.id === "ano-anomalydino" ? { ...f, ...lacking } : f));
        const other = [panelOptions({ ...panel, families: bare }),
            familyToInstall({ ...panel, families: bare }),
            learnModelName(bare, "anomaly", readTrainChoice("p0001", "anomaly"))];
        return [before, after, gone, train, readTrainChoice("p0001", "segmentation"), lost, install, other];
    })()"""
    names = "familyToInstall, learnModelName, panelOptions, readTrainChoice, saveTrainChoice"
    module = ("components", "train-choice.js")
    before, after, gone, train, other, lost, install, fallback = node_json(module, names, expression)
    assert before == [{}, {"name": "AnomalyDINO · ViT-S/14", "chosen": False, "recommended": True}]
    assert after == [
        {"family": "ano-dinomaly", "variant": "vitb14"},
        {"name": "Dinomaly · ViT-B/14", "chosen": True, "recommended": False},
    ]
    assert gone == {} and train == {"family": "ano-musc"} and other is None
    assert lost == [{}, {"name": "AnomalyDINO · ViT-S/14", "chosen": False, "recommended": True}]
    assert install == [{}, "ano-anomalydino"]
    assert fallback == [
        {"family": "ano-dinomaly"},
        None,
        {"name": "Dinomaly · ViT-S/14", "chosen": False, "recommended": False},
    ]
    panel = read_static("js", "components", "learn-panel.js")
    assert "getOptions = null" in panel and "s.getOptions()" not in panel and "modelNote(s)" in panel
    train_panel = read_static("js", "components", "train-panel.js")
    assert "saveTrainChoice(s.project.id, s.project.type, choice)" in train_panel
    assert "query: startQuery(s.project)" in train_panel


@needs_node
def test_the_picker_starts_from_the_address_else_from_the_choice_kept_and_writes_back_only_on_train():
    shown = dom_run(
        ("components", "train-choice.js"),
        """
        const written = [];
        globalThis.history = { state: null, replaceState: (_state, _title, url) => written.push(url) };
        globalThis.location = { hash: "#/p/p1/models/train" };
        const empty = mod.startQuery({ id: "p1", type: "classification" });
        mod.saveTrainChoice("p1", "classification", { family: "cls-memory", variant: "s" });
        const browsed = mod.startQuery({ id: "p1", type: "classification" });  // a choice for Learn is not a run
        mod.saveLastRun("p1", "classification", { family: "cls-memory", variant: "s", params: { epochs: 4 } });
        const kept = mod.startQuery({ id: "p1", type: "classification" });
        globalThis.location.hash = "#/p/p1/models/train?network=other";
        const address = mod.startQuery({ id: "p1", type: "classification" });
        mod.placeChoice("p1", { group: null, network: "cls-memory", size: null });
        globalThis.location.hash = "#/p/p1/models/runs";
        mod.placeChoice("p1", { group: null, network: "cls-memory", size: null });
        return [empty, kept, address.network, written.length, browsed];
        """,
    )
    empty, kept, network, writes, browsed = shown
    assert empty == browsed == {} and kept == {"network": "cls-memory", "size": "s"}
    assert network == "other" and writes == 1


@needs_node
def test_the_parameters_of_the_last_run_come_back_only_for_its_network():
    shown = dom_run(
        ("components", "train-choice.js"),
        """
        globalThis.location = { hash: "#/p/p1/models/train" };
        const project = { id: "p1", type: "classification" };
        const none = mod.startParams(project);
        mod.saveLastRun("p1", "classification", { family: "cls-finetune", variant: "s", params: { epochs: 4 } });
        const same = mod.startParams(project);
        globalThis.location.hash = "#/p/p1/models/train?network=other";
        return [none, same, mod.startParams(project)];
        """,
    )
    assert shown == [{}, {"epochs": 4}, {}]
