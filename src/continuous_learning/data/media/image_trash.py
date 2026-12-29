"""The trash of the images of a project: soft delete, restore and empty.

Moving images to the trash takes them out of the project (the grid, the counts, the tasks, the model) but
keeps their labels, their suggestions and their files, and the task and job each image was in; a task the
move empties is removed from the project but kept in the trash. ``restore`` brings them back as they were,
into that job (the end of the task when the whole job left; the task is made again, with its name, jobs and
job states, when the trash emptied it; a task named "Restored from trash" only when the task is gone for
another reason). ``empty`` deletes them for good: the labels go, and
so do the original, the masks, the thumbnail and the embeddings that no other project lists. All three refuse
while a job uses the project (``ProjectBusy``). The file is ``<project>/image_trash.json``
(``data/media/image_trash_file.py``).

The trash is one of the three states of an image (``IMAGE_ACTIVE``, ``IMAGE_EXCLUDED``, ``IMAGE_TRASHED`` in
``projects/image_records.py``). Moving to the trash does not tell the removal listeners, so a state that lives
apart from the index (the curation exclusions) is kept; ``empty`` and the removal for good do tell them.
"""

from collections.abc import Iterable

from continuous_learning.core.errors_projects import ProjectBusy
from continuous_learning.core.storage import utc_now
from continuous_learning.data.media.image_trash_file import Trashed, read_trash, read_trash_tasks, write_trash
from continuous_learning.data.media.images import Images
from continuous_learning.projects.tasks import Tasks


class ImageTrash:
    """Moves the images of a project to its trash and back, or deletes them for good."""

    def __init__(self, images: Images, tasks: Tasks) -> None:
        self.images = images
        self.tasks = tasks

    def entries(self, project_id: str) -> list[Trashed]:
        """List the images in the trash of a project.

        Args:
            project_id: the project id.

        Returns:
            The entries, the most recently deleted first; the images of one deletion by name.

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if the trash file cannot be read.
        """
        self.images.projects.get(project_id)
        found = read_trash(self.images.projects.path_of(project_id))
        by_name = sorted(found.values(), key=lambda item: (item.record.name.casefold(), item.record.id))
        return sorted(by_name, key=lambda item: item.deleted, reverse=True)  # stable: names stay in order

    def move(self, project_id: str, image_ids: Iterable[str]) -> list[str]:
        """Move images to the trash; their labels and suggestions stay.

        Args:
            project_id: the project id.
            image_ids: the ids; ids the project does not list are ignored.

        Returns:
            The ids that were moved.

        Raises:
            ProjectNotFound: if there is no such project.
            ProjectBusy: if a job (an import included) is using the project; a check of the images that only
                reads them does not count.
        """
        wanted = set(image_ids)
        folder = self.images.projects.path_of(project_id)
        with self.images.projects.lock(project_id):
            self._ensure_idle(project_id, reading_ok=True)
            records = self.images.load(project_id)
            stamp = utc_now()
            trash = read_trash(folder)
            places = self.tasks.places(project_id, wanted)
            for key in (key for key in records if key in wanted):
                trash[key] = Trashed(records[key], stamp, places.get(key))
            emptied = {task.id: task for task in self.tasks.emptied(project_id, wanted)}
            tasks = {**read_trash_tasks(folder), **emptied}
            write_trash(
                folder, trash, tasks.values()
            )  # first: a crash after it only leaves the image in both lists
            moved = self.images.remove(project_id, wanted, notify=False, reading_ok=True)
            self.tasks.discard(project_id, moved)
            return moved

    def restore(self, project_id: str, image_ids: Iterable[str] | None = None) -> list[str]:
        """Bring images back from the trash into the project.

        Args:
            project_id: the project id.
            image_ids: the ids (ids not in the trash are ignored); None brings back the whole trash.

        Returns:
            The ids that are back in the project.

        Raises:
            ProjectNotFound: if there is no such project.
            ProjectBusy: if a job (an import included) is using the project.
        """
        self.images.projects.get(project_id)
        folder = self.images.projects.path_of(project_id)
        with self.images.projects.lock(project_id):
            self._ensure_idle(project_id)
            trash = read_trash(folder)
            wanted = set(trash) if image_ids is None else set(image_ids)
            chosen = [item for key, item in trash.items() if key in wanted]
            added = self.images.restore(project_id, [item.record for item in chosen])
            places = {item.record.id: item.place for item in chosen if item.place is not None}
            tasks = read_trash_tasks(folder)
            self.tasks.put_back(project_id, added, places, tasks.values())
            write_trash(
                folder, {key: item for key, item in trash.items() if key not in wanted}, tasks.values()
            )
            return added

    def empty(self, project_id: str, image_ids: Iterable[str] | None = None) -> list[str]:
        """Delete trashed images for good.

        Their labels go, and so do the original, the masks, the thumbnail and the embeddings that no other
        project lists.

        Args:
            project_id: the project id.
            image_ids: the ids to delete; None empties the whole trash.

        Returns:
            The ids that were deleted.

        Raises:
            ProjectNotFound: if there is no such project.
            ProjectBusy: if a job (an import included) is using the project.
        """
        self.images.projects.get(project_id)
        folder = self.images.projects.path_of(project_id)
        with self.images.projects.lock(project_id):
            self._ensure_idle(project_id)
            trash = read_trash(folder)
            wanted = set(trash) if image_ids is None else set(image_ids)
            gone = [item for key, item in trash.items() if key in wanted]
            kept = {key: item for key, item in trash.items() if key not in wanted}
            write_trash(folder, kept, read_trash_tasks(folder).values())
            ids = [item.record.id for item in gone]
            self.images.notify_removed(project_id, ids)
            self.images.free_unlisted([item.record for item in gone])
            return ids

    def _ensure_idle(self, project_id: str, reading_ok: bool = False) -> None:
        """Refuse while a job uses the project.

        Args:
            project_id: the project id.
            reading_ok: let a job that only reads the images go on (the files stay in the trash).

        Raises:
            ProjectBusy: if a job (an import included) is using the project.
        """
        project = self.images.projects.get(project_id)
        reason = self.images.projects.busy_reason(project_id, reading_ok)
        if reason is not None:
            raise ProjectBusy(project.name, reason, project_id)
