"""Learn again on its own: the setting of a project type.

An optional setting makes a type learn again after every ``every`` new examples; it is kept in
``models/auto_learn.json`` (``auto_learn_setting.py``), off by default.

``AutoLearn.check`` runs after a label was written, and after the setting was saved as on, and queues a light
``learn_and_suggest`` with ``origin`` ``auto`` when all of this holds, in this order: the setting is on; no
learning (or embedding) of the project waits or runs; no older version was made current (a person who kept an
older version current keeps its suggestions, so a newer one would change nothing until they choose it; when
the current version is the newest, learning goes on and the new version waits in Versions for a person to make
it current); the type has at least ``MIN_SUPPORT`` examples, below which nothing is Likely, and a first
version; the last automatic learning did not fail, or ``every`` more examples came since; every image has an
embedding and the weights are available (an automatic learning never queues ``ml_embed`` and never downloads,
because the consent is a person's); ``every`` new examples came since the newest version; the last automatic
learning ended more than ``COOLDOWN`` seconds ago. Anything else does nothing; the state says why.

The anomaly type follows the same rule with its own learning: an example is an image labelled Normal or with a
defect class (unit: images), the minimum is ``MIN_NORMAL`` images labelled Normal (below it there is no
threshold, so no suggestion), the job is the ``learn_and_suggest`` of the family of the newest version
(``ml/anomaly/learn.py``) with its variant and parameters, and "the weights are on this computer" means the
backbone of that variant; there is no embedding to wait for.

A type of boxes follows the same rule with its own unit and job: an example is an image of the support,
Complete or No object (the images a detection family learns from; an In progress image does not count), the
minimum is ``MIN_BOX_SUPPORT`` such images (the levels of boxes are calibrated on the boxes of a validation
share of them), the job is the ``ml_train`` of the family of the newest version (``ml/detection/detect.py``)
with its variant and parameters on the best device, and "the weights are on this computer" means every
component of the variant; there is no embedding to wait for.

A type of classes whose newest version was fine-tuned (``approach`` ``finetune``) follows the rule of boxes
with its own job: the ``ml_train`` of that family (``ml/learning/finetune.py``) with its variant and
parameters on the best device, and "the weights are on this computer" means the pretrained weights of its
component; there is no embedding to wait for.

A segmentation type follows the rule of boxes: an example is an image of the support (marked complete), the
minimum is ``MIN_BOX_SUPPORT`` such images, the job is the ``ml_train`` of the segmenter of the newest version
(``ml/segmentation/segment.py``) with its variant and parameters.

The learning is the one a person starts, with the family, variant, size, views and head of the newest version.
It waits in the queue behind what runs, never cancels or reorders a job, never touches a label and never makes
a version current: a person chooses that, looking at the measure on the reference.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from continuous_learning.core.errors import UNKNOWN_CODE, AppError
from continuous_learning.core.job import ACTIVE_STATES, FAILED, FINISHED_STATES, RUNNING, Job
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import CLASSIFIER_TYPES, OBJECT_TYPES, SHAPE_TYPES
from continuous_learning.labeling.classes.filters import ensure_classifier_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly import choice as anomaly_choice
from continuous_learning.ml.anomaly import learn as anomaly_learn
from continuous_learning.ml.anomaly import learn_state as anomaly_state
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import is_cached, missing_weights
from continuous_learning.ml.core import finetune_choice
from continuous_learning.ml.core.train_run import TRAIN
from continuous_learning.ml.detection.choice import choose, is_detector
from continuous_learning.ml.detection.detect import submit_train
from continuous_learning.ml.detection.state import box_learn_state
from continuous_learning.ml.embeddings.embed import EMBED, Extractor, choose_extractor
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.embeddings.heads import HEAD_AUTO
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe
from continuous_learning.ml.learning import finetune
from continuous_learning.ml.learning.auto_learn_setting import read_auto_learn
from continuous_learning.ml.learning.auto_learn_state import (
    BELOW_MIN,
    COUNTING,
    DAMAGED,
    ERROR,
    NO_VERSION,
    NO_WEIGHTS,
    NOT_EMBEDDED,
    OFF,
    PINNED,
    QUEUED,
    READY,
    RUNNING_STATE,
    AutoState,
    below_min,
)
from continuous_learning.ml.learning.learn import LEARN, submit_learn
from continuous_learning.ml.learning.memory_family import MemoryFamily
from continuous_learning.ml.learning.state import learn_state
from continuous_learning.ml.segmentation import segment
from continuous_learning.ml.segmentation import state as segment_state
from continuous_learning.ml.versions.models import read_card
from continuous_learning.ml.versions.versions import list_runs, read_current, run_of
from continuous_learning.projects.project_models import ANOMALY, require_type
from continuous_learning.projects.type_specs import TYPE_SPECS

# The types that learn again on their own: every known type
AUTO_TYPES: frozenset[str] = frozenset(TYPE_SPECS)
COOLDOWN = 60.0  # seconds between the end of an automatic learning and the start of the next
AUTO_ORIGIN = "auto"  # the ``origin`` of a learning started here


@dataclass
class AutoMemory:
    """What the server remembers between two checks (lost on a restart: nothing here is a result).

    Attributes:
        lock: held while a check decides and queues, so two quick label writes queue one job.
        queued: ``(project, type)`` to the job last queued by a check and the examples it had then.
        errors: ``(project, type)`` to the code of the last failure and the examples it happened at.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    queued: dict[tuple[str, str], tuple[str, int]] = field(default_factory=dict)
    errors: dict[tuple[str, str], tuple[str, int]] = field(default_factory=dict)


def seconds_since(stamp: str | None, now: datetime) -> float:
    """Tell how long ago a stored time was.

    Args:
        stamp: an ISO 8601 time of a job, or None.
        now: the time now.

    Returns:
        The seconds, or infinity for no time.
    """
    return float("inf") if stamp is None else (now - datetime.fromisoformat(stamp)).total_seconds()


def utc_now() -> datetime:
    """Give the time now (the clock of ``AutoLearn``).

    Returns:
        The current UTC time.
    """
    return datetime.now(UTC)


class AutoLearn:
    """Decide whether a type learns again now and queue its learning when it does.

    The learning is the one of the newest version (``submit_learn`` or a training) with the consent never
    given and ``origin`` ``auto``: it waits in the queue behind whatever is running, never cancels or reorders
    a job, and never touches a label. It is built for one call (the collaborators of the app can be replaced
    in tests); ``memory`` is the one thing kept.

    Args:
        memory: what is remembered between checks (one per server).
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        components: the component catalogue.
        devices: the device probe.
        now: the clock (tests set it).
        families: the family catalogue (the families that train); None reads the in-tree one.
    """

    def __init__(
        self,
        memory: AutoMemory,
        scheduler: Scheduler,
        images: Images,
        labels: Labels,
        components: Components,
        devices: DeviceProbe,
        now: Callable[[], datetime] = utc_now,
        families: Families | None = None,
    ) -> None:
        self.memory = memory
        self.scheduler = scheduler
        self.images = images
        self.labels = labels
        self.components = components
        self.devices = devices
        self.now = now
        self.families = families or Families()

    def state(self, project_id: str, annotation_type: str) -> AutoState:
        """Say what the setting of a type is doing, without starting anything.

        Args:
            project_id: the project.
            annotation_type: the annotation type.

        Returns:
            The state; a card that cannot be read or a component that is gone give ``error`` with the code.

        Raises:
            ProjectNotFound: if the project does not exist.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
        """
        state = self.look(project_id, annotation_type)[0]
        return replace(state, state=COUNTING) if state.state == READY else state

    def check(self, project_id: str, annotation_type: str) -> AutoState:
        """Learn again when every condition holds (call it after a label was written).

        Args:
            project_id: the project.
            annotation_type: the annotation type.

        Returns:
            The state after the check; ``queued`` when this call queued the learning.

        Raises:
            ProjectNotFound: if the project does not exist.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
        """
        with self.memory.lock:
            state, card = self.look(project_id, annotation_type)
            if state.state != READY or card is None:
                return state
            return self.start(project_id, annotation_type, state, card)

    def look(self, project_id: str, annotation_type: str) -> tuple[AutoState, JsonObject | None]:
        """Apply the conditions in order and give the first that holds.

        Args:
            project_id: the project.
            annotation_type: the annotation type.

        Returns:
            The state (``ready`` when a learning must be queued now) and, then, the newest card.

        Raises:
            ProjectNotFound: if the project does not exist.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
        """
        require_type(self.images.projects.get(project_id), annotation_type)
        objects = annotation_type in OBJECT_TYPES
        anomaly = annotation_type == ANOMALY
        if not objects and not anomaly:
            ensure_classifier_type(annotation_type)
        project_dir = self.images.projects.path_of(project_id)
        setting = read_auto_learn(project_dir, annotation_type)
        if not setting.enabled:
            return AutoState(False, setting.every, OFF), None
        every = setting.every
        busy = self.active(project_id, annotation_type)
        state_of = (
            segment_state.segment_learn_state
            if annotation_type in SHAPE_TYPES
            else box_learn_state
            if objects
            else anomaly_state.learn_state
            if anomaly
            else learn_state
        )
        learn = state_of(self.images, self.labels, project_id, annotation_type)
        base = AutoState(True, every, COUNTING, learn.new_since_last, learn.latest, learn.support)
        if busy is not None:
            running = busy.state == RUNNING
            upcoming = self.upcoming(project_dir, busy, learn.latest)
            before = base.since if upcoming is None else (upcoming - 1 or None)  # the version it builds on
            state = replace(base, state=RUNNING_STATE if running else QUEUED, since=before, next=upcoming)
            return state, None
        current = read_current(project_dir, annotation_type)
        if current is not None and current != learn.latest:
            return replace(base, state=PINNED, current=current), None
        if below_min(annotation_type, learn):
            return replace(base, state=BELOW_MIN), None
        if learn.latest is None:
            return replace(base, state=NO_VERSION), None
        failed = self.failure(project_id, annotation_type, learn.support, every)
        if failed is not None:
            return replace(base, state=ERROR, reason=failed), None
        return self.conditions(project_id, annotation_type, base, read_card(project_dir, learn.latest))

    def upcoming(self, project_dir: Path, job: Job, latest: int | None) -> int | None:
        """Give the number of the version a learning that waits or runs makes.

        Args:
            project_dir: the project folder.
            job: the job.
            latest: the number of the newest version.

        Returns:
            The newest number when its card already names this job (the version is written before the
            suggestions), else the one after it; None for an embedding or when there is no version yet.
        """
        if job.kind not in (LEARN, TRAIN) or latest is None:
            return None
        return latest if read_card(project_dir, latest).get("job") == job.id else latest + 1

    def active(self, project_id: str, annotation_type: str) -> Job | None:
        """Find the learning of the type (or an embedding of the project) that is waiting or running.

        Args:
            project_id: the project.
            annotation_type: the annotation type.

        Returns:
            The newest such job, or None.
        """
        for job in self.scheduler.list(project_id):
            if job.state not in ACTIVE_STATES:
                continue
            learning = job.kind in (LEARN, TRAIN) and job.params.get("type") == annotation_type
            if learning or (job.kind == EMBED and annotation_type in CLASSIFIER_TYPES):
                return job
        return None

    def failure(self, project_id: str, annotation_type: str, support: int, every: int) -> str | None:
        """Tell whether the last automatic learning failed and its next attempt is not due yet.

        Args:
            project_id: the project.
            annotation_type: the annotation type.
            support: the examples now.
            every: the new examples between two learnings.

        Returns:
            The code of the failure, or None.
        """
        key = (project_id, annotation_type)
        queued = self.memory.queued.get(key)
        if queued is not None:
            job = next((item for item in self.scheduler.list(project_id) if item.id == queued[0]), None)
            if job is not None and job.state == FAILED:
                self.memory.errors[key] = (job.error_code or UNKNOWN_CODE, queued[1])
            if job is None or job.state in FINISHED_STATES:
                del self.memory.queued[key]
        found = self.memory.errors.get(key)
        if found is None:
            return None
        if support >= found[1] + every:
            del self.memory.errors[key]
            return None
        return found[0]

    def conditions(
        self, project_id: str, annotation_type: str, base: AutoState, card: JsonObject
    ) -> tuple[AutoState, JsonObject | None]:
        """Check what the learning needs: every image embedded, the weights, enough new examples, no cooldown.

        Args:
            project_id: the project.
            annotation_type: the annotation type.
            base: the state so far.
            card: the card of the newest version (its extractor is the one used).

        Returns:
            The state and, when it is ``ready``, the card.
        """
        if annotation_type in OBJECT_TYPES:
            return self.box_conditions(project_id, annotation_type, base, card)
        if annotation_type == ANOMALY:
            return self.anomaly_conditions(project_id, annotation_type, base, card)
        if card.get("approach") == finetune_choice.FINETUNE:
            return self.finetune_conditions(project_id, annotation_type, base, card)
        try:
            extractor = self.extractor_of(card)
        except (AppError, ValueError, KeyError, TypeError) as error:
            return replace(
                base, state=ERROR, reason=error.code if isinstance(error, AppError) else DAMAGED
            ), None
        root = self.images.projects.workspace.root
        missing = len(EmbeddingStore(root, extractor.fingerprint).missing(self.images.active(project_id)))
        if missing:
            return replace(base, state=NOT_EMBEDDED, missing=missing), None
        if not is_cached(root, extractor.component, extractor.variant):
            return replace(base, state=NO_WEIGHTS), None
        if base.count < base.every or self.cooling(project_id, annotation_type):
            return base, None
        return replace(base, state=READY), card

    def box_conditions(
        self, project_id: str, annotation_type: str, base: AutoState, card: JsonObject
    ) -> tuple[AutoState, JsonObject | None]:
        """Check what a training of objects needs: its family, its weights and enough new images.

        Args:
            project_id: the project.
            annotation_type: the annotation type of boxes, polygons and masks.
            base: the state so far.
            card: the card of the newest version (its family, variant and parameters are used again).

        Returns:
            The state and, when it is ``ready``, the card.
        """
        try:
            choice = choose(
                self.families,
                self.devices,
                str(card["family"]),
                str(card["variant"]),
                AUTO,
                dict(card.get("params") or {}),
                self.components,
                segment_state.is_segmenter if annotation_type in SHAPE_TYPES else is_detector,
            )
        except (AppError, ValueError, KeyError, TypeError) as error:
            return replace(
                base, state=ERROR, reason=error.code if isinstance(error, AppError) else DAMAGED
            ), None
        if missing_weights(self.images.projects.workspace.root, choice.parts):
            return replace(base, state=NO_WEIGHTS), None
        if base.count < base.every or self.cooling(project_id, annotation_type):
            return base, None
        return replace(base, state=READY), card

    def finetune_conditions(
        self, project_id: str, annotation_type: str, base: AutoState, card: JsonObject
    ) -> tuple[AutoState, JsonObject | None]:
        """Check what a fine-tuning of classes needs: its family, the weights of its component, new examples.

        Args:
            project_id: the project.
            annotation_type: the annotation type of classes.
            base: the state so far.
            card: the card of the newest version (its family, variant and parameters are used again).

        Returns:
            The state and, when it is ``ready``, the card.
        """
        try:
            choice = finetune_choice.choose(
                self.families,
                self.components,
                self.devices,
                str(card["family"]),
                str(card["variant"]),
                AUTO,
                dict(card.get("params") or {}),
            )
        except (AppError, ValueError, KeyError, TypeError) as error:
            return replace(
                base, state=ERROR, reason=error.code if isinstance(error, AppError) else DAMAGED
            ), None
        root = self.images.projects.workspace.root
        if missing_weights(root, [(choice.component, choice.component_variant)]):
            return replace(base, state=NO_WEIGHTS), None
        if base.count < base.every or self.cooling(project_id, annotation_type):
            return base, None
        return replace(base, state=READY), card

    def anomaly_conditions(
        self, project_id: str, annotation_type: str, base: AutoState, card: JsonObject
    ) -> tuple[AutoState, JsonObject | None]:
        """Check what an anomaly learning needs: its family, the weights of its backbone, new images.

        Args:
            project_id: the project.
            annotation_type: the anomaly type.
            base: the state so far.
            card: the card of the newest version (its family, variant and parameters are used again).

        Returns:
            The state and, when it is ``ready``, the card.
        """
        try:
            choice = anomaly_choice.choose(
                self.families,
                self.devices,
                self.components,
                str(card["family"]),
                str(card["variant"]),
                AUTO,
                dict(card.get("params") or {}),
            )
        except (AppError, ValueError, KeyError, TypeError) as error:
            return replace(
                base, state=ERROR, reason=error.code if isinstance(error, AppError) else DAMAGED
            ), None
        if not is_cached(self.images.projects.workspace.root, choice.component, choice.component_variant):
            return replace(base, state=NO_WEIGHTS), None
        if base.count < base.every or self.cooling(project_id, annotation_type):
            return base, None
        return replace(base, state=READY), card

    def extractor_of(self, card: JsonObject) -> Extractor:
        """Rebuild the extractor of a card: the same backbone, variant, size and views.

        Args:
            card: the card.

        Returns:
            The extractor (its fingerprint names the cache of the embeddings).

        Raises:
            ComponentNotFound: if the component of the card no longer exists.
            KeyError: if the card has no extractor.
            ValueError: if the size or the views are not allowed.
        """
        found = card["extractor"]
        component = self.components.get(str(found["component"]))
        return choose_extractor(
            component, str(found["variant"]), "cpu", int(found["size"]), int(found["views"])
        )

    def cooling(self, project_id: str, annotation_type: str) -> bool:
        """Tell whether an automatic learning ended less than ``COOLDOWN`` seconds ago.

        Args:
            project_id: the project.
            annotation_type: the annotation type.

        Returns:
            True while the cooldown lasts.
        """
        now = self.now()
        return any(
            job.kind in (LEARN, TRAIN)
            and job.params.get("origin") == AUTO_ORIGIN
            and job.params.get("type") == annotation_type
            and job.state in FINISHED_STATES
            and seconds_since(job.finished, now) < COOLDOWN
            for job in self.scheduler.list(project_id)
        )

    def start(self, project_id: str, annotation_type: str, state: AutoState, card: JsonObject) -> AutoState:
        """Queue the light learning of an automatic version.

        Args:
            project_id: the project.
            annotation_type: the annotation type.
            state: the state that said ``ready``.
            card: the card of the newest version (family, variant, size, views and head come from it).

        Returns:
            ``queued``, or ``error`` with the code when the job could not be queued (it is tried again after
            ``every`` more examples).
        """
        if annotation_type in OBJECT_TYPES:
            return self.start_boxes(project_id, annotation_type, state, card)
        if annotation_type == ANOMALY:
            return self.start_anomaly(project_id, annotation_type, state, card)
        if card.get("approach") == finetune_choice.FINETUNE:
            return self.start_finetune(project_id, annotation_type, state, card)
        project_dir = self.images.projects.path_of(project_id)
        found = card["extractor"]
        run = run_of(list_runs(project_dir, annotation_type)).get(int(card["number"]), {})
        head = str(run.get("params", {}).get("head", HEAD_AUTO))
        key = (project_id, annotation_type)
        try:
            family = MemoryFamily(
                str(card["family"]),
                int(card["family_version"]),
                str(found["component"]),
                str(found["variant"]),
                self.families.get(str(card["family"])).licence,
            )
            job = submit_learn(
                self.scheduler,
                self.images,
                self.labels,
                self.components,
                self.devices,
                project_id,
                annotation_type,
                family.component,
                family.variant,
                AUTO,
                False,
                int(found["size"]),
                head,
                views=int(found["views"]),
                family=family,
                origin=AUTO_ORIGIN,
            )
        except AppError as error:
            self.memory.errors[key] = (error.code, state.support)
            return replace(state, state=ERROR, reason=error.code)
        self.memory.queued[key] = (job.id, state.support)
        return replace(state, state=QUEUED)

    def start_boxes(
        self, project_id: str, annotation_type: str, state: AutoState, card: JsonObject
    ) -> AutoState:
        """Queue the training of an automatic version of boxes, polygons or masks, as the newest was trained.

        Args:
            project_id: the project.
            annotation_type: the annotation type of boxes, polygons and masks.
            state: the state that said ``ready``.
            card: the card of the newest version.

        Returns:
            ``queued``, or ``error`` with the code when the job could not be queued (it is tried again after
            ``every`` more examples).
        """
        key = (project_id, annotation_type)
        shared = (self.scheduler, self.images, self.labels, self.families, self.devices, project_id)
        found = (
            annotation_type,
            str(card["family"]),
            str(card["variant"]),
            AUTO,
            dict(card.get("params") or {}),
        )
        try:
            if annotation_type in SHAPE_TYPES:
                job = segment.submit_train(*shared, *found, consent=False, origin=AUTO_ORIGIN)
            else:
                job = submit_train(
                    *shared, *found, components=self.components, consent=False, origin=AUTO_ORIGIN
                )
        except AppError as error:
            self.memory.errors[key] = (error.code, state.support)
            return replace(state, state=ERROR, reason=error.code)
        self.memory.queued[key] = (job.id, state.support)
        return replace(state, state=QUEUED)

    def start_finetune(
        self, project_id: str, annotation_type: str, state: AutoState, card: JsonObject
    ) -> AutoState:
        """Queue the fine-tuning of an automatic version of classes, as the newest version was trained.

        Args:
            project_id: the project.
            annotation_type: the annotation type of classes.
            state: the state that said ``ready``.
            card: the card of the newest version.

        Returns:
            ``queued``, or ``error`` with the code when the job could not be queued (it is tried again after
            ``every`` more examples).
        """
        key = (project_id, annotation_type)
        try:
            job = finetune.submit_train(
                self.scheduler,
                self.images,
                self.labels,
                self.families,
                self.components,
                self.devices,
                project_id,
                annotation_type,
                str(card["family"]),
                str(card["variant"]),
                AUTO,
                dict(card.get("params") or {}),
                consent=False,
                origin=AUTO_ORIGIN,
            )
        except AppError as error:
            self.memory.errors[key] = (error.code, state.support)
            return replace(state, state=ERROR, reason=error.code)
        self.memory.queued[key] = (job.id, state.support)
        return replace(state, state=QUEUED)

    def start_anomaly(
        self, project_id: str, annotation_type: str, state: AutoState, card: JsonObject
    ) -> AutoState:
        """Queue the learning of an automatic version of the anomaly type, as the newest version learned.

        Args:
            project_id: the project.
            annotation_type: the anomaly type.
            state: the state that said ``ready``.
            card: the card of the newest version.

        Returns:
            ``queued``, or ``error`` with the code when the job could not be queued (it is tried again after
            ``every`` more examples).
        """
        key = (project_id, annotation_type)
        try:
            job = anomaly_learn.submit_learn(
                self.scheduler,
                self.images,
                self.labels,
                self.families,
                self.devices,
                self.components,
                project_id,
                annotation_type,
                str(card["family"]),
                str(card["variant"]),
                AUTO,
                dict(card.get("params") or {}),
                consent=False,
                origin=AUTO_ORIGIN,
            )
        except AppError as error:
            self.memory.errors[key] = (error.code, state.support)
            return replace(state, state=ERROR, reason=error.code)
        self.memory.queued[key] = (job.id, state.support)
        return replace(state, state=QUEUED)
