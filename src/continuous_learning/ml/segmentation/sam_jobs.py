"""The click-to-segment jobs: the network and device of a request, and the encoding that already covers it."""

from pathlib import Path

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.job import Job
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.ml.catalog.component_types import Component
from continuous_learning.ml.catalog.components import Components, check_installed
from continuous_learning.ml.core.bench_interactive import INTERACTIVE_FAMILIES
from continuous_learning.ml.envs.devices import DeviceProbe, resolve_device
from continuous_learning.ml.segmentation.sam import (
    DEFAULT_COMPONENT,
    SAM_ENCODE,
    SamChoice,
    choose,
)

INTERACTIVE_COMPONENTS = frozenset(INTERACTIVE_FAMILIES.values())


def interactive_component(components: Components, component_id: str) -> Component:
    """Find a segmenter click-to-segment can run.

    Args:
        components: the component catalogue.
        component_id: ``sam21`` or ``mobilesam``.

    Returns:
        The component.

    Raises:
        InvalidRequest: if the component is not one of the click-to-segment networks.
    """
    if component_id not in INTERACTIVE_COMPONENTS:
        raise InvalidRequest("component")
    return components.get(component_id)


def interactive_choice(
    components: Components, devices: DeviceProbe, device: str, component_id: str = DEFAULT_COMPONENT
) -> tuple[SamChoice, str, Path]:
    """Choose the network of click-to-segment for a device.

    Args:
        components: the component catalogue.
        devices: the device probe.
        device: ``auto`` or a device id.
        component_id: the network (``sam21`` or ``mobilesam``).

    Returns:
        The choice (the default variant of the device, half precision), the resolved device and the ML Python.

    Raises:
        InvalidRequest: if the component is not a click-to-segment network.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        ComponentNotInstalled: if the ML Python lacks a module (the answer names the ``sam`` extra).
    """
    component = interactive_component(components, component_id)
    probe = devices.get()
    resolved = resolve_device(device, probe)
    check_installed(component, probe)
    return choose(component, None, resolved), resolved, devices.python


def family_of(component_id: str) -> str:
    """Give the click-to-segment family that runs a component (the key its bench result is recorded under).

    Args:
        component_id: ``sam21`` or ``mobilesam``.

    Returns:
        The family id (``int-sam21``, ``int-mobilesam``).
    """
    return next(family for family, found in INTERACTIVE_FAMILIES.items() if found == component_id)


def covering_job(
    scheduler: Scheduler, project_id: str, choice: SamChoice, device: str, missing: list[str]
) -> Job | None:
    """Find an encoding still queued or running that computes all the missing images.

    Args:
        scheduler: the job queue.
        project_id: the project.
        choice: the network.
        device: the device.
        missing: the images without an embedding.

    Returns:
        The job, or None.
    """
    found = scheduler.find_active(
        SAM_ENCODE,
        project_id,
        {
            "component": choice.component.id,
            "variant": choice.variant.id,
            "device": device,
            "precision": choice.precision,
        },
    )
    if found is None:
        return None
    covered = found.params.get("images")
    return found if covered is None or set(missing) <= set(str(covered).split(",")) else None
