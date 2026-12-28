import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from functools import cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors import AppError
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.examples import Examples
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.summaries import ClassImport, ImportedBoxes
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.embeddings.embed import choose_extractor
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.learning.auto_learn import AutoLearn, AutoMemory
from continuous_learning.ml.learning.auto_learn_setting import AutoLearnSetting, write_auto_learn
from continuous_learning.ml.learning.finetune import submit_train
from continuous_learning.ml.learning.learn import submit_learn
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

FAST_LIMITS = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)

FORMAT_BY_EXTENSION = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".webp": "WEBP",
}


def write_image(path: Path, seed: int = 0, size=(64, 48), orientation: int | None = None, mode="RGB") -> Path:
    """Write a small picture whose bytes depend on ``seed`` (so two seeds are two different images)."""
    image = Image.new("RGB", size, ((seed * 37) % 256, (seed * 91) % 256, (seed * 53) % 256))
    for step in range(3):  # a few distinct pixels, so that no two seeds give the same file
        image.putpixel(((seed + step * 7) % size[0], (seed // 3 + step) % size[1]), (255, 255, 255))
    if mode != "RGB":
        image = image.convert(mode)
    options = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        options["exif"] = exif
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, FORMAT_BY_EXTENSION[path.suffix.lower()], **options)
    return path


@pytest.fixture
def make_image():
    return write_image


def write_mask(path: Path, size=(64, 48)) -> Path:
    """Write a segmentation mask (two values) and return the path."""
    data = np.resize(np.array((0, 255), dtype=np.uint8), size[0] * size[1]).reshape(size[1], size[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data).save(path)
    return path


class Dataset:
    """Builds class folders with distinct images (and, when asked, a mask next to each photo)."""

    def __init__(self) -> None:
        self.seed = 1000

    def build(
        self, root: Path, spec: dict[str, int], inner: tuple[str, ...] = (), masks: bool = False
    ) -> Path:
        """Write ``root/<name>/<inner...>/<n>.jpg`` for every name of ``spec`` (the number of photos)."""
        for name, count in spec.items():
            for number in range(count):
                self.seed += 1
                folder = root.joinpath(name, *inner)
                write_image(folder / f"{number}.jpg", seed=self.seed)
                if masks:
                    write_mask(folder / f"{number}.png")
        return root


@pytest.fixture
def dataset():
    return Dataset()


# A workspace written by the code released before annotation types (format 1), not by hand: a project.json
# with ``tasks``, classes c001 Crack and c002 Free, the labels of four images (c001; c002 in a batch; c002 in
# a batch with a suggestion of c001; c001 then cleared) and the saved label index.
RELEASED = Path(__file__).parent / "continuous_learning" / "fixtures" / "released_format_1"


@pytest.fixture
def released_workspace(tmp_path):
    """Copy the released workspace into a temporary folder and give its root."""
    target = tmp_path / "released"
    shutil.copytree(RELEASED, target)
    return target


@pytest.fixture
def workspace(tmp_path):
    """Open an empty workspace in a temporary folder."""
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    """The projects of the ``workspace`` fixture."""
    return Projects(workspace)


@pytest.fixture
def queue(workspace):
    """A started scheduler of the ``workspace`` fixture, shut down after the test."""
    scheduler = Scheduler(workspace)
    scheduler.start()
    yield scheduler
    scheduler.shutdown()


FAKE_BACKBONE = Path(__file__).parent / "continuous_learning" / "ml" / "fake_backbone.py"


def fake_component_data(weights: dict | None = None, model: str = "fake") -> dict:
    """The file of a fake backbone component: no torch, no download unless ``weights`` is given."""
    return {
        "component_version": 1,
        "id": "fakenet",
        "kind": "backbone",
        "name": {"pt": "Rede falsa", "en": "Fake network"},
        "extra": "",
        "requires": [],
        "worker": "fake_backbone.py",
        "licence": {"code": "Apache-2.0", "weights": "none", "source": "tests", "verified": True},
        "preprocessing": {
            "decode_mode": "rgb8_exif",
            "resize": "squash",
            "interpolation": "bicubic",
            "size": 56,
            "sizes": [56, 112],
            "multiple_of": 14,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.25, 0.25, 0.25],
        },
        "output": {"token": "cls", "normalise": "l2", "dtype": "float32"},
        "variants": [
            {
                "id": "tiny",
                "alias": "fakenet-t",
                "label": "Tiny",
                "model": model,
                "dim": 48,
                "params_m": 0,
                "default_for": ["cpu", "mps", "cuda"],
                "batch": {"cpu": 2, "mps": 2, "cuda": 2},
                "weights": weights,
            }
        ],
    }


def write_fake_component(folder: Path, weights: dict | None = None, model: str = "fake") -> Path:
    """Write the fake component and its worker in a folder (a catalogue root) and give the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FAKE_BACKBONE, folder / "fake_backbone.py")
    (folder / "fakenet.json").write_text(json.dumps(fake_component_data(weights, model)), encoding="utf-8")
    return folder


@pytest.fixture
def fake_components(tmp_path):
    """A component catalogue holding only the fake backbone ``fakenet``."""
    return Components((write_fake_component(tmp_path / "components"),))


class ComponentKit:
    """The helpers above, for tests that build their own fake component (conftest is not importable)."""

    data = staticmethod(fake_component_data)
    write = staticmethod(write_fake_component)


@pytest.fixture
def component_kit():
    return ComponentKit


COUNT_CUDA = "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)"


@cache
def cuda_device_count(python: str) -> int:
    """Count the CUDA devices torch sees in a Python: 0 without torch, without CUDA or without a GPU."""
    try:
        found = subprocess.run(
            [python, "-c", COUNT_CUDA],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except OSError:
        return 0
    return int(found.stdout.strip() or 0) if found.returncode == 0 else 0


@pytest.fixture
def cuda_python():
    """The ML Python (``CONTINUOUS_LEARNING_ML_PYTHON``, else this one) when its torch sees a CUDA device.

    The tests that ask for it are marked ``gpu`` (``pytest -m gpu``); they are skipped without such a device.
    """
    python = os.environ.get("CONTINUOUS_LEARNING_ML_PYTHON") or sys.executable
    if not cuda_device_count(python):
        pytest.skip("the ML Python has no torch with a CUDA device")
    return python


FAKE_TRAINER = Path(__file__).parent / "continuous_learning" / "ml" / "fake_trainer.py"
DETECTION_CONTRACT = Path(__file__).parent / "continuous_learning" / "ml" / "detection_contract.py"


@pytest.fixture(scope="session")
def detection_contract():
    """The shared contract checks of the detection families (``tests/continuous_learning/ml``)."""
    spec = importlib.util.spec_from_file_location("detection_contract", DETECTION_CONTRACT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MASK_CONTRACT = Path(__file__).parent / "continuous_learning" / "ml" / "mask_contract.py"


@pytest.fixture(scope="session")
def mask_contract():
    """The shared contract checks of the segmentation families (``tests/continuous_learning/ml``)."""
    spec = importlib.util.spec_from_file_location("mask_contract", MASK_CONTRACT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COLOURS = ((200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40))


def write_colour_image(path: Path, kind: int, seed: int) -> Path:
    """A noisy picture in the colour of a class (``kind``), so the fake trainer and backbone see the class."""
    rng = np.random.default_rng(seed)
    pixels = np.asarray(COLOURS[kind], dtype=float) + rng.normal(0, 30, size=(24, 24, 3))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(path)
    return path


def finetune_families() -> Families:
    """The in-tree catalogue where ``cls-finetune-timm`` runs the fake trainer on the fake component."""
    families = Families()
    real = families.families["cls-finetune-timm"]
    properties = dict(real.params["properties"])
    properties["image_size"] = {**properties["image_size"], "enum": [56, 112], "default": 56}
    properties["delay_ms"] = {  # a knob of the fake trainer: a pause per epoch, to cancel
        "type": "integer",
        "minimum": 0,
        "maximum": 5000,
        "default": 0,
        "x-label": {"pt": "Pausa", "en": "Pause"},
    }
    properties["fits"] = {  # a knob of the fake trainer: the most images per batch that fit (0: any)
        "type": "integer",
        "minimum": 0,
        "maximum": 256,
        "default": 0,
        "x-label": {"pt": "Cabe", "en": "Fits"},
    }
    families.families[real.id] = replace(
        real,
        params={**real.params, "properties": properties},
        worker=FAKE_TRAINER,
        requires=(),
        variants=(
            {"id": "tiny", "component_variant": "fakenet:tiny", "label": "Tiny", "default_for": ["cpu"]},
            {"id": "other", "component_variant": "fakenet:tiny", "label": "Other", "default_for": []},
        ),
    )
    return families


class TrainKit:
    """A workspace with a project of coloured images, the fake trainer as ``cls-finetune-timm`` and the fake
    backbone as its component, so a training runs end to end without torch."""

    def __init__(self, workspace, components, folder):
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.images.add_removal_listener(self.labels.discard)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()
        self.components = components
        self.devices = DeviceProbe(Path(sys.executable), [])
        self.families = finetune_families()
        self.folder = folder
        self.pid = self.projects.create("Colours").id
        self.class_ids = [self.classes.add(self.pid, name).id for name in ("Red", "Green", "Blue")]

    def populate(self, per_class, teach, references, kinds=3):
        """``per_class`` images per class: the first ``teach`` get a human label, the next ``references`` a
        reference label, the rest nothing. Returns the ids and their classes."""
        while len(self.class_ids) < kinds:
            self.class_ids.append(self.classes.add(self.pid, f"Extra {len(self.class_ids)}").id)
        paths, truth = [], []
        for kind in range(kinds):
            for number in range(per_class):
                paths.append(
                    write_colour_image(self.folder / f"{kind}-{number}.png", kind, kind * 1000 + number)
                )
                truth.append((kind, number))
        self.images.ingest(
            self.pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        by_name = {record.name: image_id for image_id, record in self.images.load(self.pid).items()}
        ids, classes = [], {}
        for path, (kind, number) in zip(paths, truth, strict=True):
            image_id = by_name[path.name]
            ids.append(image_id)
            classes[image_id] = self.class_ids[kind]
            if number < teach:
                self.labels.set_class(self.pid, image_id, self.class_ids[kind], 0)
            elif number < teach + references:
                self.labels.import_references(
                    self.pid, [ClassImport(image_id, self.class_ids[kind])], "measure_some"
                )
        return ids, classes

    def train(self, **options):
        """Submit a fine-tuning of the project (3 epochs unless ``params`` says otherwise); give the job."""
        params = options.pop("params", {"epochs": 3})
        return submit_train(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.components,
            self.devices,
            self.pid,
            device="cpu",
            params=params,
            limits=FAST_LIMITS,
            **options,
        )


@pytest.fixture
def train_kit(tmp_path, fake_components):
    with Workspace.open(tmp_path / "ws") as workspace:
        kit = TrainKit(workspace, fake_components, tmp_path / "src")
        yield kit
        kit.scheduler.shutdown()


class AutoKit:
    """A workspace with a project of three classes whose images already have embeddings with structure, to
    learn again on its own: ``pool`` holds the images nobody labelled, each with its true class."""

    DIM = 48
    NAMES = ("Rose", "Tulip", "Daisy")

    def __init__(self, root, components, folder, templates=None):
        self.templates = templates
        self.components = components
        self.folder = folder
        self.moment = datetime(2026, 1, 1, tzinfo=UTC)
        self.devices = DeviceProbe(Path(sys.executable), [])
        self.memory = AutoMemory()
        self.root = root
        self._open()
        self.pid = self.projects.create("Flowers").id
        self.class_ids = [self.classes.add(self.pid, name).id for name in self.NAMES]
        self.pool = []
        self.seed = 0

    def _open(self):
        """Open the workspace and the stores on it."""
        workspace = Workspace.open(self.root)
        self.workspace = workspace
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.images.add_removal_listener(self.labels.discard)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()

    def close(self):
        """Stop the scheduler and release the workspace."""
        self.scheduler.shutdown()
        self.workspace.close()

    @property
    def project_dir(self):
        return self.projects.path_of(self.pid)

    @property
    def extractor(self):
        return choose_extractor(self.components.get("fakenet"), None, "cpu")

    def clock(self):
        return self.moment

    def auto(self):
        return AutoLearn(
            self.memory, self.scheduler, self.images, self.labels, self.components, self.devices, self.clock
        )

    def check_now(self):
        self.auto().check(self.pid, "classification")

    def add(self, per_class, embed=True):
        """Add ``per_class`` unlabelled images of each class (with embeddings unless ``embed`` is false)."""
        paths, kinds = [], []
        for kind in range(len(self.NAMES)):
            for _ in range(per_class):
                self.seed += 1
                paths.append(write_colour_image(self.folder / f"{self.seed}.png", kind, self.seed))
                kinds.append(kind)
        before = set(self.images.load(self.pid))
        self.images.ingest(
            self.pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        known = self.images.load(self.pid)
        ids = [image_id for image_id, record in known.items() if image_id not in before]
        by_name = {known[image_id].name: image_id for image_id in ids}
        ordered = [by_name[path.name] for path in paths]
        if embed:
            rng = np.random.default_rng(self.seed)
            centres = np.random.default_rng(99).normal(size=(len(self.NAMES), self.DIM))
            rows = centres[kinds] + 0.12 * rng.normal(size=(len(ordered), self.DIM))
            rows = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
            EmbeddingStore(self.scheduler.workspace.root, self.extractor.fingerprint).add(ordered, rows)
        self.pool.extend(zip(ordered, kinds, strict=True))
        return ordered

    def label(self, count):
        """Label ``count`` images of the pool as a person (the classes take turns)."""
        done = []
        for _ in range(count):
            position = next(i for i, item in enumerate(self.pool) if item[1] == len(done) % len(self.NAMES))
            image_id, kind = self.pool.pop(position)
            self.labels.set_class(self.pid, image_id, self.class_ids[kind], 0)
            done.append(image_id)
        return done

    def learn(self, **options):
        """Learn once, as a person would, and wait for the card."""
        job = submit_learn(
            self.scheduler,
            self.images,
            self.labels,
            self.components,
            self.devices,
            self.pid,
            component_id="fakenet",
            **options,
        )
        return self.scheduler.wait(job.id, 60)

    def enable(self, every=5):
        write_auto_learn(self.project_dir, "classification", AutoLearnSetting(True, every))

    def started(self):
        """The learning jobs queued by a check, oldest first."""
        jobs = [job for job in self.scheduler.list(self.pid) if job.params.get("origin") == "auto"]
        return list(reversed(jobs))

    def ready(self, every=5, support=36):
        """A first version a person made from ``support`` examples, the setting on and the images embedded."""
        if self.templates is None:
            self.build_ready(support)
        else:
            self.templates.restore(self, support)
        self.enable(every)

    def build_ready(self, support):
        """Add, label and learn the images of the first version (the slow part of ``ready``)."""
        self.add(support // len(self.NAMES) + 10)
        self.label(support)
        assert self.learn().state == "done"


class ReadyTemplates:
    """The workspaces ``AutoKit.ready`` would build, built once per process and copied for each test.

    The only absolute path a workspace keeps is the source folder of the images in ``images.json``; a copy
    gets the images copied to the folder of its kit and that path rewritten.
    """

    def __init__(self, root: Path, components: Components) -> None:
        self.root = root
        self.components = components
        self.built: dict[int, tuple[AutoKit, dict]] = {}

    def restore(self, kit: AutoKit, support: int) -> None:
        """Turn the empty ``kit`` into one with the first version learned, as ``ready`` builds it."""
        if support not in self.built:
            self.built[support] = self._build(support)
        template, state = self.built[support]
        kit.close()
        shutil.rmtree(kit.root)
        shutil.copytree(template.root, kit.root)
        if kit.folder.exists():
            shutil.rmtree(kit.folder)
        shutil.copytree(template.folder, kit.folder)
        self._rewrite(kit.root, template.folder, kit.folder)
        kit._open()
        kit.pid, kit.class_ids, kit.seed = state["pid"], state["class_ids"], state["seed"]
        kit.pool = list(state["pool"])

    def _build(self, support: int) -> tuple["AutoKit", dict]:
        base = self.root / f"support-{support}"
        kit = AutoKit(base / "ws", self.components, base / "src")
        kit.build_ready(support)
        kit.close()
        state = {"pid": kit.pid, "class_ids": kit.class_ids, "seed": kit.seed, "pool": list(kit.pool)}
        return kit, state

    @staticmethod
    def _rewrite(root: Path, old: Path, new: Path) -> None:
        for path in root.rglob("images.json"):
            text = path.read_text(encoding="utf-8")
            path.write_text(text.replace(json.dumps(str(old))[1:-1], json.dumps(str(new))[1:-1]), "utf-8")


@pytest.fixture(scope="session")
def ready_templates(tmp_path_factory):
    """The templates of ``AutoKit.ready`` of this process, with a fake component catalogue of their own."""
    root = tmp_path_factory.mktemp("ready-templates")
    return ReadyTemplates(root, Components((write_fake_component(root / "components"),)))


@pytest.fixture
def auto_kit(tmp_path, fake_components, ready_templates):
    kit = AutoKit(tmp_path / "ws", fake_components, tmp_path / "src", ready_templates)
    yield kit
    kit.close()


@pytest.fixture
def fake_families():
    return finetune_families()


@pytest.fixture
def colour_image():
    return write_colour_image


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class ExampleKit:
    """A fake publisher: a zip of class folders served from a local server, and the catalogue entry for it."""

    def __init__(self, root: Path, address: str) -> None:
        self.root = root
        self.address = address
        self.folder = root / "catalogue"
        self.url = f"{address}/archive.zip"

    def build(self, counts=None, bad=None, **changes) -> Examples:
        counts = counts or {"cracked": 3, "healthy": 4}
        with self._archive() as bundle:
            for index, (name, count) in enumerate(counts.items()):
                for number in range(count):
                    image = write_image(self.root / "one.jpg", seed=number + 100 * index)
                    bundle.write(image, f"top/processed/{name}/{name}_{number}.jpg")
            bundle.writestr("top/processed/notes.txt", "not an image")
            bundle.writestr("top/other/ignored.jpg", b"never read")
            if bad:
                bundle.writestr(bad, b"x")
        return self._entry(sum(counts.values()), sorted(counts), changes)

    def build_boxes(self, count=6, **changes) -> Examples:
        """A detection archive: ``top/processed/images/img_<n>.jpg`` with a Pascal VOC file each."""
        with self._archive() as bundle:
            for number in range(count):
                bundle.write(
                    write_image(self.root / "one.jpg", seed=number), f"top/processed/images/img_{number}.jpg"
                )
                name = ("cat", "dog")[number % 2]
                box = "<xmin>4</xmin><ymin>4</ymin><xmax>30</xmax><ymax>30</ymax>"
                voc = f"<annotation><filename>img_{number}.jpg</filename><size><width>64</width>"
                voc += f"<height>48</height></size><object><name>{name}</name><bndbox>{box}</bndbox></object>"
                voc += "</annotation>"
                bundle.writestr(f"top/processed/annotations/img_{number}.xml", voc)
            bundle.writestr("top/processed/readme.txt", "not an image")
        folders = {"type": "detection", "images_folder": "images", "annotations_folder": "annotations"}
        return self._entry(count, ["cat", "dog"], {**folders, **changes})

    def _archive(self) -> zipfile.ZipFile:
        (self.root / "site").mkdir(exist_ok=True)
        return zipfile.ZipFile(self.root / "site" / "archive.zip", "w")

    def _entry(self, images, classes, changes) -> Examples:
        data = (self.root / "site" / "archive.zip").read_bytes()
        entry = {
            "id": "tiles",
            "type": "classification",
            "name": {"pt": "Pisos", "en": "Tiles"},
            "description": {"pt": "Pisos.", "en": "Tiles."},
            "author": "Someone",
            "source": "https://example.org/dataset",
            "licence": "CC BY 4.0",
            "licence_url": "https://example.org/licence",
            "url": "https://example.org/archive.zip",
            "file": "archive.zip",
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "folder": "top/processed",
            "images": images,
            "classes": classes,
            **changes,
        }
        self.folder.mkdir(exist_ok=True)
        (self.folder / "tiles.json").write_text(json.dumps(entry), encoding="utf-8")
        return Examples((self.folder,))


@pytest.fixture
def example_kit(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(tmp_path / "site")))
    (tmp_path / "site").mkdir()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield ExampleKit(tmp_path, f"http://127.0.0.1:{server.server_address[1]}")
    server.shutdown()
    server.server_close()


def look_then_meet(meet, find, *args):
    """Look for a twin, then wait for the other call to look too (it cannot while a lock keeps it out)."""
    found = find(*args)
    try:
        meet.wait()
    except threading.BrokenBarrierError:
        pass
    return found


def call_into(answers, call):
    answers.append(call())


# The first call may probe the hardware in a subprocess, which takes long on a loaded machine.
JOIN_LIMIT = 300


def two_calls_at_once(monkeypatch, scheduler, call):
    """Run a call from two threads whose twin checks meet before either submits.

    Without one lock around the check and the submit, both calls see no twin and queue a job each.

    Returns:
        The answers of the two calls (fewer when a call raised).
    """
    meet = threading.Barrier(2, timeout=1)
    monkeypatch.setattr(scheduler, "find_active", partial(look_then_meet, meet, scheduler.find_active))
    answers = []
    threads = [threading.Thread(target=call_into, args=(answers, call)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(JOIN_LIMIT)
    monkeypatch.delattr(scheduler, "find_active")
    return answers


@pytest.fixture
def at_once(monkeypatch):
    """Call ``at_once(scheduler, call)`` to run ``call`` twice at the same moment (``two_calls_at_once``)."""
    return partial(two_calls_at_once, monkeypatch)


@pytest.fixture
def idle_queue(tmp_path):
    """A job queue that is never started: what is submitted stays queued."""
    with Workspace.open(tmp_path / "idle-queue") as workspace:
        yield Scheduler(workspace)


def answer_of(answers: Mapping[str, ImportedBoxes | AppError]) -> ImportedBoxes:
    """Give the answer of an import of objects for one image (a batch of one), raising its error.

    Args:
        answers: the answers of the batch, one image.

    Returns:
        What was done to the image.

    Raises:
        AppError: why the image failed.
    """
    (answer,) = answers.values()
    if isinstance(answer, AppError):
        raise answer
    return answer


class WriteDuringRead:
    """Stands for ``read_json``: the first call reads the file, then writes before giving the content."""

    def __init__(self, real, write):
        self.real = real
        self.write = write
        self.done = False

    def __call__(self, *args, **kwargs):
        data = self.real(*args, **kwargs)
        if not self.done:
            self.done = True
            self.write()
        return data


def same_stamp(info):
    """Stands for ``file_stamp``: every file looks unchanged, so only the content tells a write."""
    return (1, 1)
