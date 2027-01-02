"""Route of the box suggestions from a text per class (OWLv2), for the images a person chose.

``POST /api/projects/{id}/types/{type}/suggestions/text`` queues the ``text_prompt`` job
(``ml/detection/text_prompt.py``): the chosen images nobody labelled get the boxes OWLv2 finds for the text of
each class, as Uncertain suggestions with their score, reviewed like the suggestions of a version.
"""

from fastapi import APIRouter
from pydantic import Field

from continuous_learning.ml.detection.text_prompt import submit_text_prompt
from continuous_learning.ml.envs.devices import AUTO
from continuous_learning.web.api.deps import ComponentsDep, DevicesDep, ImagesDep, LabelsDep, SchedulerDep
from continuous_learning.web.api.job_schemas import JobOut, job_out
from continuous_learning.web.api.schemas import TYPE_PATH, Strict

router = APIRouter(prefix="/api")
IMAGES_MAX = 10_000  # the most images one request names (the pieces of a selection in Data)


class TextPromptIn(Strict):
    """Body of ``POST .../suggestions/text``: the chosen images, a text per class, the variant and consent."""

    image_ids: list[str] = Field(min_length=1, max_length=IMAGES_MAX)
    texts: dict[str, str] = Field(min_length=1)
    variant: str | None = None
    device: str = AUTO
    consent: bool = False


@router.post(TYPE_PATH + "/suggestions/text", status_code=202)
def suggest_from_text(
    project_id: str,
    annotation_type: str,
    body: TextPromptIn,
    images: ImagesDep,
    labels: LabelsDep,
    components: ComponentsDep,
    devices: DevicesDep,
    scheduler: SchedulerDep,
) -> JobOut:
    """Queue the suggestions by text for the chosen images.

    Args:
        project_id: the project.
        annotation_type: the annotation type of boxes.
        body: the images, the text of each class (an empty one is not looked for; at most ``TEXT_MAX``
            characters, ``ml/detection/text_prompt.py``), the OWLv2 variant (the default of the device when
            None), the device and whether the person agreed to download the files.
        images: the image store.
        labels: the label store.
        components: the catalogue.
        devices: the device probe.
        scheduler: the job queue.

    Returns:
        The ``text_prompt`` job (or the one of the project already waiting or running); its result has
        ``chosen``, ``predicted``, ``suggested`` (images that got a box), ``empty`` (images where the text
        found none) and ``labeled`` (chosen images left as they were). 404
        ``project_not_found``, ``type_not_found`` or ``component_not_found``, 409 ``weights_consent_required``
        or ``component_not_installed``, 422 ``invalid_request`` (``texts``) or ``type_not_available``.
    """
    job = submit_text_prompt(
        scheduler,
        images,
        labels,
        components,
        devices,
        project_id,
        annotation_type,
        image_ids=body.image_ids,
        texts=body.texts,
        variant_id=body.variant,
        device=body.device,
        consent=body.consent,
    )
    return job_out(job, scheduler.ahead(job.id))
