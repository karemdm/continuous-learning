# ruff: noqa: E501 (lines of JavaScript)

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "storage-card.js")

# a server with one weights file, run folders and a trash to clear; the components cannot be read
SETUP = """
const asked = [];
const answers = {
  "/api/storage": { busy: null, weights: { files: [{ network: "rfdetr-nano", used: true, revision: "abcdef0123456789", versions: [{ project_name: "Parts", type: "detection", number: 2 }] }] }, embeddings: { vectors: 6, projects: [{ id: "p 1", name: "Parts", vectors: 4 }, { id: "p2", name: "Tools", vectors: 2 }] }, caches: { pip: false, hub: false, thumbs: false, runs: true, trash: true }, files: { runs: 3 }, paths: Object.fromEntries(["home", "weights", "pip", "hub", "embeddings", "thumbs", "runs", "trash"].map((kind) => [kind, [`C:/cl/${kind}`]])) },
  "/api/families": { families: [{ id: "det", variants: [{ id: "x", weights: { component: "rfdetr", variant: "nano", label: "RF-DETR Nano" } }] }] },
  "/api/storage/settings": { clear_weights_after_learning: false },
  "/api/trash": { projects: [{ id: "a", name: "Old" }, { id: "b", name: "Older" }] },
};
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  asked.push([init.method ?? "GET", path]);
  const body = init.method === "POST" ? {} : answers[path] ?? null;
  return { ok: body !== null, status: body ? 200 : 404, headers: new Headers(), json: async () => body ?? { code: "not_found" } };
};
const region = document.createElement("div");
region.id = "toasts";
const card = document.createElement("section");
const store = document.createElement("div");
store.setAttribute("data-storage-body", "");
const components = document.createElement("div");
components.setAttribute("data-components-body", "");
card.append(store);
document.body.append(region, card, components);
const leave = new AbortController();
await mod.showStorage(card, components, leave.signal);
const block = (kind) => store.querySelector(`[data-storage-block="${kind}"]`);
const clearBlock = async (kind) => {
  asked.length = 0;
  block(kind).querySelector(".storage-head button").click();
  const dialog = document.querySelector("dialog");
  const said = [...dialog.querySelectorAll(".dialog-body p")].map((p) => p.textContent);
  dialog.querySelector(".dialog-foot .btn-danger").click();
  await tick();
  return { said, posted: asked.filter(([method]) => method === "POST") };
};
"""


@needs_node
def test_the_data_folder_comes_before_the_caches_with_its_own_copy_path():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const body = document.querySelector("[data-storage-body]");
        const titles = [...body.querySelectorAll("h3")].map((heading) => heading.textContent);
        const home = body.querySelector(".path-line");
        return [titles, home.querySelector("code").textContent, body.querySelectorAll(".path-line button").length];
        """,
    )
    titles, path, copies = shown
    assert titles == ["ui.storage.home.title", "ui.storage.caches.title", "ui.storage.weights.title"]
    assert path == "C:/cl/home"
    assert copies == 1  # one Copy path, on the data folder; each cache writes its folder as a line


def test_the_run_folders_left_by_jobs_have_a_block_to_clear():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const runs = block("runs");
        const copy = runs.querySelector("[data-storage-path]");
        return [runs.querySelector("h4").textContent, copy.textContent, await clearBlock("runs"),
          ["runs", "thumbs"].map((kind) => block(kind).children.at(-2).textContent)];
        """,
    )
    title, path, cleared, says = shown
    assert says == ["ui.storage.holds", "ui.storage.empty"]  # every cache row says what it holds
    assert title == "ui.storage.kind.runs.title"
    assert path == "C:/cl/runs"  # the folder is written under the cache, with no button
    assert cleared == {
        "said": ["ui.storage.kind.runs.what", "ui.storage.confirm.rebuilt", ""],
        "posted": [["POST", "/api/storage/runs/clear"]],
    }


@needs_node
def test_the_embeddings_of_one_project_are_cleared_with_its_id_in_the_query_and_the_card_reads_one_report():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const read = asked.filter(([method]) => method === "GET").map(([, path]) => path);
        asked.length = 0;
        block("embeddings").querySelector('[data-storage="clear-project"]').click();
        document.querySelector("dialog .dialog-foot .btn-danger").click();
        await tick();
        return { read, posted: asked.filter(([method]) => method === "POST") };
        """,
    )
    assert "/api/cache" not in shown["read"] and "/api/storage" in shown["read"]
    assert shown["posted"] == [["POST", "/api/storage/embeddings/clear?project=p%201"]]


@needs_node
def test_one_project_holding_the_whole_embeddings_cache_gets_no_line_of_its_own():
    shown = dom_run(
        MODULE,
        SETUP.replace(
            '{ id: "p2", name: "Tools", vectors: 2 }', '{ id: "p2", name: "Tools", vectors: 0 }'
        ).replace("vectors: 6", "vectors: 4")
        + """
        const embeddings = block("embeddings");
        return [embeddings.querySelectorAll(".storage-list li").length, embeddings.querySelectorAll("button").map((button) => button.getAttribute("data-storage")).filter(Boolean)];
        """,
    )
    # the total and Clear all say it once; a line for the project would repeat both
    assert shown == [0, ["clear-embeddings"]]


@needs_node
def test_the_trash_block_empties_the_trash_and_links_to_its_page():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const trash = block("trash");
        return [trash.querySelector('[data-storage="open-trash"]').getAttribute("href"), trash.querySelector(".storage-total").textContent,
          await clearBlock("trash")];
        """,
    )
    link, count, cleared = shown
    assert link == "#/settings/trash" and count == "ui.trash.count.other"  # how many projects, not a folder
    assert cleared["said"][1] == "ui.trash.confirm.final"  # not "the app makes it again"
    assert cleared["posted"] == [["POST", "/api/storage/trash/clear"]]


@needs_node
def test_the_components_get_a_card_of_their_own():
    shown = dom_run(
        MODULE,
        SETUP + "return [components.children.length > 0, store.querySelectorAll('.field-error').length];",
    )
    assert shown == [True, 0]  # what the components say goes to their card, not to the caches


@needs_node
def test_a_weights_line_names_the_versions_that_need_it():
    versions = "[1, 2, 3, 4].map((number) => ({project_name: 'Parts', type: 'detection', number}))"
    expression = (
        f"[weightsDetail({{versions: {versions}.slice(0, 1)}}),"
        f" weightsDetail({{versions: {versions}}}),"
        " weightsDetail({versions: []}), weightsDetail({tool: true, versions: []})]"
    )
    one, many, none, tool = node_json(("components", "storage-card.js"), "weightsDetail", expression)
    assert one == many == tool == "ui.storage.weights.needed_by" and none == ""


@needs_node
def test_the_weights_list_names_the_file_like_the_catalogue_and_keeps_the_revision_in_details():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const row = block("weights").querySelector(".storage-row");
        return [row.querySelector(".storage-name").textContent, row.querySelector(".storage-detail").textContent, row.querySelector("details p").textContent];
        """,
    )
    assert shown == [
        "RF-DETR Nanoui.storage.weights.used",
        "ui.storage.weights.needed_by",
        "ui.storage.weights.revision",
    ]


@needs_node
def test_a_weights_file_is_named_by_its_model_with_the_id_beside_it_and_the_id_alone_without_a_name():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        answers["/api/storage"].weights.files = [
          { network: "dinov2reg-vits14", label: { pt: "DINOv2 com registradores ViT-S/14", en: "DINOv2 with registers ViT-S/14" }, used: false, versions: [] },
          { network: "mystery-x", label: null, used: false, versions: [] }];
        document.dispatchEvent(new CustomEvent("cl:language"));
        await tick();
        return [...block("weights").querySelectorAll(".storage-row")].map((row) => row.textContent);
        """,
    )
    assert shown == [
        "DINOv2 with registers ViT-S/14ui.storage.weights.unuseddinov2reg-vits14",
        "mystery-xui.storage.weights.unused",
    ]


@needs_node
def test_the_card_is_drawn_again_for_a_language_change_until_its_page_is_left():
    reads = dom_run(
        MODULE,
        SETUP
        + """
        const count = () => asked.filter(([, url]) => String(url).includes("/api/storage")).length;
        const first = count();
        document.dispatchEvent(new CustomEvent("cl:language"));
        await tick();
        const heard = count() - first;
        leave.abort();
        document.dispatchEvent(new CustomEvent("cl:language"));
        await tick();
        return [heard > 0, count() - first === heard];
        """,
    )
    assert reads == [True, True]


@needs_node
def test_an_unreadable_app_shows_the_error_and_try_again_in_both_the_storage_and_components_bodies():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        for (const path of Object.keys(answers)) delete answers[path];
        await mod.showStorage(card, components, leave.signal);
        const again = (body) => body.querySelectorAll('[data-storage="retry"]').length;
        const before = asked.length;
        components.querySelector('[data-storage="retry"]').click();
        await tick();
        return [[store, components].map((body) => [body.querySelector(".field-error")?.textContent.length > 0, again(body)]),
          asked.length > before];
        """,
    )
    assert shown == [[[True, 1], [True, 1]], True]


@needs_node
def test_both_bodies_say_loading_until_the_first_read_of_the_folders_ends():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const second = [document.createElement("div"), document.createElement("div")];
        second[0].setAttribute("data-storage-body", "");
        const part = document.createElement("section");
        part.append(second[0]);
        document.body.append(part);
        const pending = mod.showStorage(part, second[1], leave.signal);
        const waiting = second.map((body) => body.textContent);
        await pending;
        return [waiting, second[1].textContent !== "ui.loading"];
        """,
    )
    assert shown == [["ui.loading", "ui.loading"], True]
