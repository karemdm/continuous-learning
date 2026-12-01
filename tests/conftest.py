import importlib.util
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.images import Candidate, Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.components import Components
from continuous_learning.ml.devices import DeviceProbe
from continuous_learning.ml.families import Families
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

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


FAKE_TRAINER = Path(__file__).parent / "continuous_learning" / "ml" / "fake_trainer.py"
DETECTION_CONTRACT = Path(__file__).parent / "continuous_learning" / "ml" / "detection_contract.py"


@pytest.fixture(scope="session")
def detection_contract():
    """The shared contract checks of the detection families (``tests/continuous_learning/ml``)."""
    spec = importlib.util.spec_from_file_location("detection_contract", DETECTION_CONTRACT)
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
                self.labels.import_reference(self.pid, image_id, self.class_ids[kind], "measure_some")
        return ids, classes


@pytest.fixture
def train_kit(tmp_path, fake_components):
    with Workspace.open(tmp_path / "ws") as workspace:
        kit = TrainKit(workspace, fake_components, tmp_path / "src")
        yield kit
        kit.scheduler.shutdown()


@pytest.fixture
def fake_families():
    return finetune_families()


@pytest.fixture
def colour_image():
    return write_colour_image
