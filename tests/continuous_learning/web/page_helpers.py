"""Helpers shared by the tests of the interface files (scripts, stylesheets, templates)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from continuous_learning.web.pages import STATIC_DIR

ASSET = re.compile(r'(?:href|src)="(/static/[^"?]+)')

NODE = shutil.which("node")


def listed(script: str, name: str) -> tuple[str, ...]:
    found = re.search(name + r" = \[([^\]]+)\]", script)
    assert found is not None
    return tuple(re.findall(r'"([^"]+)"', found.group(1)))


def read_static(*parts):
    return STATIC_DIR.joinpath(*parts).read_text(encoding="utf-8")


def read_data_page():
    """The Data page: `components/data-library.js` and the modules of `components/data/` joined."""
    folder = STATIC_DIR / "js" / "components"
    files = [folder / "data-library.js", *sorted((folder / "data").glob("*.js"))]
    return "\n".join(path.read_text(encoding="utf-8") for path in files)


REVIEW_CORE = ("review-answers.js", "review-view.js", "review-levels.js")


def read_review_core():
    """The review shared by every shape kind (`components/review/`) joined."""
    return "\n".join(read_static("js", "components", "review", name) for name in REVIEW_CORE)


def read_shapes_group(name):
    """A tool of `components/shapes` (`mask-<name>.js` and its parts `<name>-*.js`) joined.

    The review and the threshold also read the shared review modules.
    """
    folder = STATIC_DIR / "js" / "components" / "shapes"
    files = [folder / f"mask-{name}.js", *sorted(folder.glob(f"{name}-*.js"))]
    source = "\n".join(path.read_text(encoding="utf-8") for path in files)
    return "\n".join([source, read_review_core()]) if name in ("review", "threshold") else source


def read_label_css():
    """The stylesheets of the Label workspace joined in the order the page loads them."""
    page = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    names = re.findall(r"/static/css/(label[a-z-]*[.]css)", page)
    return "\n".join(read_static("css", name) for name in names)


REVIEW_SHARED = ("review/review-scope.js", "conflict-dialog.js")

LABEL_SCREEN_MODULES = (
    "label-answer.js",
    "label-config.js",
    "label-helpers.js",
    "label-init.js",
    "label-multi.js",
    "label-nav.js",
    "label-paint.js",
    "label-review.js",
    "label-screen.js",
    "label-state.js",
    "label-wire.js",
)


def read_label_screen():
    """The modules of the Label screen joined, with the review modules it shares.

    The screen is split in the modules of `LABEL_SCREEN_MODULES` (the other files of `components/label` are
    parts it uses, read on their own).
    """
    folder = STATIC_DIR / "js" / "components" / "label"
    paths = [
        *(folder / name for name in LABEL_SCREEN_MODULES),
        *(folder.parent / name for name in REVIEW_SHARED),
    ]
    return "\n".join(path.read_text(encoding="utf-8") for path in paths)


def read_polygon_editor():
    """The modules of the polygon editor joined (the editor is split in `components/shapes/polygon-*.js`)."""
    folder = STATIC_DIR / "js" / "components" / "shapes"
    names = ("editor", "state", "dom", "view", "query", "edit", "pointer", "api", "helpers", "config")
    return "\n".join((folder / f"polygon-{name}.js").read_text(encoding="utf-8") for name in names)


def read_labeled_dialog():
    """The labelled import: the source dialog, the preview dialog and the parts both previews share."""
    names = ("labeled-dialog.js", "labeled-preview.js", "import-preview.js")
    return "\n".join(read_static("js", "components", name) for name in names)


BOX_SCREEN_MODULES = (
    "box-screen.js",
    "box-state.js",
    "box-open.js",
    "box-build.js",
    "box-hooks.js",
    "box-paint.js",
    "box-strip.js",
    "box-marks.js",
    "box-answers.js",
    "box-data.js",
    "box-nav.js",
    "box-shortcuts.js",
)


def read_box_screen():
    """The source of the box Label screen.

    Its modules in `components/boxes`, then the review modules it shares.
    """
    source = "\n".join(read_static("js", "components", "boxes", name) for name in BOX_SCREEN_MODULES)
    return "\n".join([source, *(read_static("js", "components", name) for name in REVIEW_SHARED)])


BOX_REVIEW_MODULES = (
    "box-review.js",
    "box-review-state.js",
    "box-review-view.js",
    "box-review-answers.js",
    "box-review-drag.js",
    "box-review-api.js",
)

BOX_EDITOR_MODULES = (
    "box-editor.js",
    "box-geometry.js",
    "box-editor-state.js",
    "box-editor-view.js",
    "box-editor-api.js",
    "box-editor-pointer.js",
)

BOX_DIALOG_MODULES = (
    "boxes-dialog.js",
    "boxes-dialog-parts.js",
    "boxes-dialog-source.js",
    "boxes-dialog-preview.js",
)

BOX_SPLIT = {
    "box-review.js": BOX_REVIEW_MODULES,
    "box-editor.js": BOX_EDITOR_MODULES,
    "boxes-dialog.js": BOX_DIALOG_MODULES,
}


def read_component(name):
    """A component by file name; the box screens live in `components/boxes`.

    The review, the editor and the import dialogs are each several modules, read joined.
    """
    if name == "box-screen.js":
        return read_box_screen()
    if name == "label-screen.js":
        return read_label_screen()
    if name in BOX_SPLIT:
        source = "\n".join(read_static("js", "components", "boxes", part) for part in BOX_SPLIT[name])
        return "\n".join([source, read_review_core()]) if name == "box-review.js" else source
    if name in BOX_SCREEN_MODULES:
        return read_static("js", "components", "boxes", name)
    return read_static("js", "components", *name.split("/"))


def scripts():
    """Every script of the interface with its path."""
    return [(path, path.read_text(encoding="utf-8")) for path in sorted((STATIC_DIR / "js").rglob("*.js"))]


def node_json(module: tuple[str, ...], names: str, expression: str):
    """Evaluate an expression with functions of a module in Node (pure functions need no browser).

    Args:
        module: the path of the module under ``static/js``.
        names: what to import, for example ``"pickNextStep"``.
        expression: the JavaScript expression whose value (as JSON) is returned.

    Returns:
        The value of the expression.
    """
    url = STATIC_DIR.joinpath("js", *module).as_uri()
    script = f'import {{ {names} }} from "{url}";\nconsole.log(JSON.stringify({expression}));'
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(done.stdout)


needs_node = pytest.mark.skipif(NODE is None, reason="Node is not installed")

# for `dom_run`: make the keys of the map, the errors view, Compare and the batch sample known, as `main.js`
# does, and give `keyPress(code, key, extra)`, a key press by its physical key and its character, and
# `keyEvent(type, code, key, extra)`, the same as an event to dispatch
WIDGET_KEYS = f"""
const hotkeys = await import("{STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()}");
const catalog = await import("{STATIC_DIR.joinpath("js", "shell", "key-catalog.js").as_uri()}");
hotkeys.declareHotkeys(catalog.WIDGET_KEYS);
const keyPress = (code, key = "", extra = {{}}) => ({{
  code, key, target: null, repeat: false, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false,
  ...extra,
}});
const keyEvent = (type, code, key = "", extra = {{}}) => {{
  const {{ target, ...fields }} = keyPress(code, key, extra);
  return Object.assign(new Event(type, {{ bubbles: true, cancelable: true }}), fields);
}};
"""

# a script that makes the shared read of the job list of a project lapse at once, for a test that draws a page
# again with other jobs right after the first
JOB_LISTS_LAPSE = """
const realTimeout = window.setTimeout;
window.setTimeout = (fn, ms, ...args) => (ms === 1500 ? fn(...args) : realTimeout(fn, ms, ...args));
"""

NETWORKS = (
    "const net = (id, group, approach = 'memory', extra = {}) => ({id, group, approach, variants: [{id: 's'}],"  # noqa: E501 (JavaScript)
    " ...extra});"
)

COMPONENTS = STATIC_DIR / "js" / "components"


def color_math(expression):
    """Evaluate an expression with the functions of ``color-math.js`` in Node.

    Args:
        expression: the JavaScript expression whose value (as JSON) is returned.

    Returns:
        The value of the expression.
    """
    return node_json(
        ("components", "color-math.js"), "clamp, isHex, hexToHsv, hsvToHex, areaKey, hueKey", expression
    )


RUN_ROWS = """[
  {state: "done", family: "f", variant: "nano", device: "cpu", started: "2026-01-01T10:00:00Z",
   finished: "2026-01-01T10:10:00Z", epochs: 10, support: {images: 6}},
  {state: "done", family: "f", variant: "nano", device: "cpu", started: "2026-01-01T09:00:00Z",
   finished: "2026-01-01T09:20:00Z", epochs: 10, support: {images: 6}},
  {state: "done", family: "f", variant: "nano", device: "cuda:0", started: "2026-01-01T08:00:00Z",
   finished: "2026-01-01T08:01:00Z", epochs: 10, support: {images: 6}},
  {state: "failed", family: "f", variant: "nano", device: "cpu", started: "2026-01-01T07:00:00Z",
   finished: "2026-01-01T07:00:05Z", epochs: 1, support: {images: 6}},
  {state: "done", family: "f", variant: "base", device: "cpu", started: "2026-01-01T06:00:00Z",
   finished: "2026-01-01T09:00:00Z", epochs: 1, support: {images: 1}}
]"""

MASK_NAMES = (
    "workSize, bitsFrom, unpack, stampSegment, fullResolution, combine, bitsHas, bitsExtent, maskChanged,"
    " stepSize, clampSize, sizeOfSlider, sliderOfSize, smoothPoint, ringOffset"
)

SAM_NAMES = (
    "candidateHint, candidateKey, decodeBody, isDrag, isWide, placeBeside, "
    "preparingText, relativeBox, stepCandidate"
)

CONVERT_NAMES = "polygonBits, ringsCross, simplifyOutline, simplifyRing"


def css_rules(css: str, selector: str) -> list[str]:
    """Give the declarations of every rule of a stylesheet whose selector list names a selector.

    Args:
        css: the stylesheet.
        selector: the selector, for example ``".label-work"``.

    Returns:
        The declarations of each rule, in the order of the stylesheet.
    """
    pattern = r"(?:^|[{},])\s*([^{}]*?" + re.escape(selector) + r"(?![\w-])[^{}]*)\{([^{}]*)\}"
    return [body for _, body in re.findall(pattern, css)]


def picture_floor(css: str) -> tuple[int, int]:
    """Read the floor of the picture of Label: the pixels and the share of the window height.

    Args:
        css: the stylesheets of Label.

    Returns:
        ``(pixels, percent)`` of ``--picture-min: max(<pixels>px, <percent>dvh)``.
    """
    found = re.search(r"--picture-min: max\((\d+)px, (\d+)dvh\)", css)
    assert found, "the picture of Label has no floor"
    return int(found.group(1)), int(found.group(2))


GEOMETRY = ("components", "curation", "map-geometry.js")

DOCS = Path(__file__).resolve().parents[3] / "docs"

# copy the boxes of the previous labeled image
COPY_KEYS = (
    "ui.boxes.copy.label",
    "ui.boxes.copy.hint.one",
    "ui.boxes.copy.hint.other",
    "ui.boxes.copy.none",
    "ui.boxes.copy.has_boxes",
    "ui.boxes.copy.failed",
    "ui.boxes.copy.note.one",
    "ui.boxes.copy.note.other",
    "ui.boxes.copy.keep",
    "ui.boxes.copy.kept",
    "ui.boxes.copy.info_term",
    "ui.boxes.copy.info.one",
    "ui.boxes.copy.info.other",
    "ui.boxes.copy.pending",
    "ui.boxes.keys.copy",
    "ui.boxes.copy.pick.arrow",
    "ui.boxes.copy.pick.hint",
    "ui.boxes.copy.pick.title",
    "ui.boxes.copy.pick.intro",
    "ui.boxes.copy.pick.class",
    "ui.boxes.copy.pick.all_classes",
    "ui.boxes.copy.pick.objects",
    "ui.boxes.copy.pick.count",
    "ui.boxes.copy.pick.go",
    "ui.boxes.copy.pick.none",
)


def node_run(module: tuple[str, ...], script: str, late: bool = False) -> object:
    """Run a script that imports a module of the interface in Node.

    Args:
        module: the module to import as ``mod``.
        script: the body of an async function whose returned value is printed as JSON.
        late: leave the import to the script (``mod = await load()``), for a module that reads the page.

    Returns:
        The value the script returned.
    """
    uri = STATIC_DIR.joinpath("js", *module).as_uri()
    code = (
        "globalThis.window = globalThis;\n"
        + (f'const load = () => import("{uri}");\n' if late else f'const mod = await import("{uri}");\n')
        + f"const result = await (async () => {{ {script} }})();\n"
        "console.log(JSON.stringify(result));\nprocess.exit(0);"
    )
    done = subprocess.run(  # the script goes on stdin: a whole page is longer than a command line may be
        [NODE, "--input-type=module"],
        input=code,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr[-4000:]  # the error of the script, not only its exit status
    return json.loads(done.stdout)


def paused_learning(kind: str) -> str:
    """JavaScript that answers the requests of a learn panel as a project of a type with a paused learning.

    Args:
        kind: the annotation type of the project.

    Returns:
        The script that sets ``fetch``, to put before the page is built.
    """
    return (
        f'const paused = {{ id: "l1", kind: "learn_and_suggest", state: "cancelled", resumable: true,\n'
        f'  params: {{ type: "{kind}" }} }};\n'
        "globalThis.fetch = async (url) => {\n"
        "  const path = String(url);\n"
        f'  const families = {{ families: [{{ id: "f1", functionality: "{kind}" }}] }};\n'
        "  const rest = { models: [], current: null, state: { can_learn: true },\n"
        "    notes: [], tags: [], classes: [] };\n"
        '  const body = path.includes("/api/families") ? families\n'
        '    : path.includes("/api/jobs") ? { jobs: [paused] } : rest;\n'
        "  return { ok: true, status: 200, headers: { get: () => null }, json: async () => body };\n"
        "};\n"
    )


# polygons and masks, and copying only some of the objects
SHAPE_COPY_KEYS = (
    "ui.shapes.copy.hint.one",
    "ui.shapes.copy.hint.other",
    "ui.shapes.copy.none",
    "ui.shapes.copy.has_boxes",
    "ui.shapes.copy.failed",
    "ui.shapes.copy.note.one",
    "ui.shapes.copy.note.other",
    "ui.shapes.copy.info.one",
    "ui.shapes.copy.info.other",
    "ui.shapes.keys.copy",
    "ui.shapes.copy.pick.hint",
    "ui.shapes.copy.pick.intro",
    "ui.shapes.copy.pick.kind.polygon",
    "ui.shapes.copy.pick.kind.mask",
)

CATALOG_FILE = STATIC_DIR / "js" / "shell" / "key-catalog.js"


def run_node(script: str):
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(done.stdout)


def label_fixture(kind: str = "classification") -> str:
    """JavaScript for a project of one annotation type on its Label screen (after ``page_script``).

    ``labelRoutes(over)`` answers the calls of the screen and ``openLabel(routes, project, scope)`` builds the
    page and mounts the screen of the type in it: ``mountLabel`` for classes, ``mountBoxes`` for the others.

    Args:
        kind: the annotation type of the project.

    Returns:
        The script to put after ``page_script()``.
    """
    mount = (
        "mod.mountLabel"
        if kind == "classification"
        else "(root, project, signal, scope) => mod.mountBoxes(root, project, signal, scope, () => {})"
    )
    return f'const TYPE = "{kind}";\nconst MOUNT = {mount};\n' + LABEL_SCREEN


LABEL_SCREEN = r"""
const PROJECT = { id: "p0001", name: "P", type: TYPE, classes: [
  { id: "c1", name: "cat", color: "#ff0000" }, { id: "c2", name: "dog", color: "#00aa00" }] };
const BASE = `/api/projects/p0001/types/${TYPE}`;
const picture = (i, over = {}) => ({ id: `i000${i}`, name: `img${i}.jpg`, aliases: [], width: 64, height: 48,
  bytes: 10, added: "2026-01-01T00:00:00+00:00", group: "train", tags: [], ready: true, label: null,
  ...over });
const PICTURES = [1, 2, 3].map((i) => picture(i));
// over: routes added or replaced
const labelRoutes = ({ pictures = PICTURES, summary = {}, over = {} } = {}) => ({
  "/api/projects/p0001/tasks": { tasks: [] },
  [`${BASE}/labels/summary`]: {
    type: TYPE, total_images: pictures.length, labeled: 0, unlabeled: pictures.length,
    per_class: {}, teaching_per_class: {},
    reference: { total: 0, per_class: {}, seen: 0, paired: 0, agree: 0, floor: 0 },
    damaged: [],
    suggestions: null, ...summary },
  [`${BASE}/goal`]: {},
  [`${BASE}/pace`]: {},
  [`${BASE}/marks`]: { marks: [] },
  [`${BASE}/notes`]: { notes: [] },
  "/api/families": { families: [] },
  "/api/jobs": { jobs: [] },
  "/api/projects/p0001/tags": { tags: [] },
  "/api/projects/p0001/images": { total: pictures.length, offset: 0, items: pictures },
  [`GET ${BASE}/labels/*`]: { rev: 0, class_id: null },
  [`PUT ${BASE}/labels/*`]: ({ body }) => ({
    rev: body.rev + 1, class_id: body.class_id, source: body.source }),
  ...over,
});
let leaveLabel = null;
const openLabel = async (routes = labelRoutes(), project = PROJECT, scope = null) => {
  leaveLabel?.abort();  // the screen opened before is left, as the router does
  leaveLabel = new AbortController();
  mockApi(routes);
  localStorage.setItem("cl.project", project.id);  // the project opened last, as the router leaves it
  buildPage();
  const root = openView("view-label");
  await MOUNT(root, project, leaveLabel.signal, scope);
  await tick();
  return root;
};
const shown = (root) => root.querySelector("#label-goto").value;  // the position written in the toolbar
const settle = async () => { for (let k = 0; k < 8; k++) await tick(); };  // the calls of one answer are in
"""

# The Label screen of a classification project (``label_fixture``).
LABEL_FIXTURE = label_fixture()

# Suggestions of a version on the three images of `LABEL_FIXTURE`: a Likely cat, a "don't know", a Likely dog.
REVIEW_FIXTURE = r"""
const SUG = { total: 3, to_label: 0, to_review: 3, labeled: 0, likely: 2, uncertain: 0, dont_know: 1,
  held_back: 0, model: 1 };
const guess = (id, class_id, level) => ({ image_id: id, has_suggestion: true, model: 1, class_id, level,
  top: class_id ? [{ class_id, score: 0.9 }] : [], near: [], rev: 0 });
const GUESSES = { i0001: guess("i0001", "c1", "likely"), i0002: guess("i0002", null, "dont_know"),
  i0003: guess("i0003", "c2", "likely") };
const reviewRoutes = (over = {}) => labelRoutes({
  pictures: PICTURES.map((p) => ({ ...p,
    suggestion: { class_id: GUESSES[p.id].class_id, level: GUESSES[p.id].level } })),
  summary: { suggestions: SUG },
  over: {
    [`${BASE}/suggestions/summary`]: SUG,
    [`${BASE}/models/1`]: { id: 1 },
    [`GET ${BASE}/suggestions/*`]: ({ url }) => GUESSES[url.split("/").at(-1).split("?")[0]],
    [`POST ${BASE}/suggestions/*`]: ({ url, body }) => ({
      rev: (body?.rev ?? 0) + 1, class_id: url.includes("/undo") ? null : "c1", source: "confirmed" }),
    ...over,
  },
});
"""

# The Data page of a project mounted as the router does (after ``page_script()``): ``mountData(project, hash,
# routes)`` gives the page, ``imageCalls()`` the queries of the image lists read and ``tabState(root)`` the
# open tab.
DATA_PAGE = r"""
const mountData = async (project = {}, hash = "", over = {}) => {
  const shape = { id: "p0001", name: "P", type: "classification", typeList: [{ id: "classification" }],
    classes: [{ id: "c1", name: "cat", color: "#ff0000" }], ...project };
  mockApi({
    "/api/projects/p0001/tasks": { tasks: [] },
    "/api/projects/p0001/images": { total: 0, offset: 0, items: [] },
    "/api/projects/p0001/tags": { tags: [] },
    ...over,
  });
  location.at = hash;
  buildPage();
  const root = openView("view-data");
  await mod.mountLibrary(root, shape, new AbortController().signal);
  await tick();
  return root;
};
const imageCalls = () => calls.filter((c) => c.url.includes("/images?")).map((c) => c.url.split("?")[1]);
const tabState = (root) => [...root.querySelectorAll("[data-tab]")]
  .filter((b) => b.getAttribute("aria-selected") === "true").map((b) => b.dataset.tab);
"""
