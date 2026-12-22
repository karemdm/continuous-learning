"""A label the person made on the Label screen counts as checked by that person.

"Check labels" lists the labels nobody has confirmed: imported, accepted from a suggestion or made by someone
else. A person who gives an image its class, or marks its objects complete, has just looked at it, so the
label is marked checked at the revision that write made (any later change makes it unchecked again).
"""

from continuous_learning.data.media.image_marks import ImageMarks
from continuous_learning.labeling.labels import Labels


def check_own_label(
    marks: ImageMarks, labels: Labels, project_id: str, annotation_type: str, image_id: str
) -> None:
    """Mark the label of an image as checked, at its current revision.

    Args:
        marks: the mark store.
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type of the label.
        image_id: the image the person just labelled.
    """
    marks.check(project_id, annotation_type, [image_id], labels.revisions(project_id, annotation_type))
