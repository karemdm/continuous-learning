"""What the browser tests share: the server address, the images they generate and the steps of the screens."""

import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image

WAIT = 30  # httpx waits 5 s by default, too short for a server busy after an import

TYPES = ("classification", "detection", "segmentation", "anomaly")
TYPE_LABELS = {
    "classification": "Classification",
    "detection": "Detection",
    "segmentation": "Segmentation",
    "anomaly": "Anomaly",
}


@dataclass(frozen=True)
class ServerInfo:
    """Where the application under test listens and keeps its data.

    Attributes:
        base: the address, for example ``http://127.0.0.1:8123``.
        home: the data folder of the run.
    """

    base: str
    home: Path


def make_images(folder: Path, count: int) -> list[Path]:
    """Write small distinct pictures, so no two are taken for copies.

    Args:
        folder: where to write them.
        count: how many pictures.

    Returns:
        The paths of the files.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in range(count):
        path = folder / f"img{number}.png"
        Image.new("RGB", (160, 120), (35 * number % 256, 90, 210 - 25 * number % 256)).save(path)
        paths.append(path)
    return paths


def api_project(server: ServerInfo, name: str, classes: dict[str, list[str]], images: list[Path]) -> str:
    """Create a project through the API, with classes and images, and wait for the import.

    Args:
        server: where the application listens.
        name: the name of the project (a short random suffix keeps it unique on a server that is reused).
        classes: the names of the classes to add, by annotation type; the types are those of the keys.
        images: the pictures to upload as one task.

    Returns:
        The id of the project.
    """
    with httpx.Client(base_url=server.base, timeout=WAIT) as client:
        created = client.post(
            "/api/projects", json={"name": f"{name} {uuid.uuid4().hex[:6]}", "types": list(classes)}
        )
        created.raise_for_status()
        project = created.json()["id"]
        for annotation_type, names in classes.items():
            for class_name in names:
                client.post(
                    f"/api/projects/{project}/types/{annotation_type}/classes", json={"name": class_name}
                )
        files = [("files", (path.name, path.read_bytes(), "image/png")) for path in images]
        job = client.post(f"/api/projects/{project}/images/upload", files=files).json()
        wait_for_job(client, job["id"])
    return str(project)


def api_box(server: ServerInfo, project: str, image: str, bbox: list[float]) -> None:
    """Give an image of a detection project one complete box, through the API.

    Args:
        server: where the application listens.
        project: the project id (its detection type has a class).
        image: the file name of the image.
        bbox: the box as ``[x, y, width, height]``, relative to the picture.
    """
    base = f"{server.base}/api/projects/{project}"
    class_id = httpx.get(f"{base}/types/detection/classes", timeout=WAIT).json()["classes"][0]["id"]
    images = httpx.get(f"{base}/images", params={"type": "detection"}, timeout=WAIT).json()["items"]
    image_id = next(item["id"] for item in images if item["name"] == image)
    body = {"rev": 0, "boxes": [{"class_id": class_id, "bbox": bbox}], "complete": True}
    saved = httpx.put(f"{base}/types/detection/labels/{image_id}/boxes", json=body, timeout=WAIT)
    saved.raise_for_status()


def wait_for_job(client: httpx.Client, job_id: str) -> None:
    """Poll a job until it ends.

    Args:
        client: the HTTP client of the application.
        job_id: the id of the job.
    """
    for _ in range(240):
        state = client.get(f"/api/jobs/{job_id}").json()["state"]
        if state in ("done", "failed", "cancelled", "interrupted"):
            assert state == "done", state
            return
        time.sleep(0.25)
    raise AssertionError("the job did not end")


LEFT = "data-e2e-left"  # marks the page on screen before ``go``, so the wait is for the page drawn after it


def go(page, server: ServerInfo, route: str) -> None:
    """Open an address of the interface and wait for the page it draws.

    An address that differs only after ``#`` from the one on screen is a navigation in the same document:
    ``goto`` returns before the router has drawn the new page, and the elements of the page before it (the
    image of Label) could still be found, so a key pressed then reaches a screen that is already closed. The
    page on screen is marked first and the wait is for a page without the mark.

    Args:
        page: the browser page.
        server: where the application listens.
        route: the part after ``#`` (for example ``/p/p0001/label``).
    """
    page.evaluate(f"() => document.querySelector('#view .view-page')?.setAttribute('{LEFT}', '')")
    page.goto(f"{server.base}/#{route}")
    page.locator(f"#view .view-page:not([{LEFT}])").first.wait_for(state="attached")


def choose_type(page, annotation_type: str) -> None:
    """Press the chip of an annotation type in the top bar.

    Args:
        page: the browser page.
        annotation_type: one of ``TYPES``.
    """
    chip = page.locator("button.chip", has_text=TYPE_LABELS[annotation_type])
    chip.click()
    page.locator("button.chip[aria-pressed=true]", has_text=TYPE_LABELS[annotation_type]).wait_for()


def image_name(page) -> str:
    """Read the name of the image on screen in Label.

    Args:
        page: the browser page.

    Returns:
        The file name.
    """
    # one read, as in ``position``: a wait and a second read could see two different drawings of the screen
    name = page.wait_for_function("() => document.querySelector('#label-name')?.textContent || null")
    return name.json_value()


def position(page) -> int:
    """Read the number of the image on screen in Label ("2 of 6" gives 2).

    Args:
        page: the browser page.

    Returns:
        The 1-based position.
    """
    # one read: the text can turn back to "Loading" between a wait and a second read (after going back)
    text = page.wait_for_function(
        "() => { const text = document.querySelector('#label-position')?.textContent ?? '';"
        " return /\\d/.test(text) ? text : null; }"
    ).json_value()
    return int(re.search(r"\d+", text).group())


def wait_for_hash(page, text: str) -> None:
    """Wait until the address of the interface (the part after ``#``) contains a text.

    Args:
        page: the browser page.
        text: what the address must contain.
    """
    page.wait_for_function("text => location.hash.includes(text)", arg=text)


def summary(server: ServerInfo, project: str, annotation_type: str) -> dict:
    """Read the label counts the server holds for an annotation type of a project.

    Args:
        server: where the application listens.
        project: the project id.
        annotation_type: one of ``TYPES``.

    Returns:
        The summary the labels route gives (``labeled``, ``per_class``, ``boxes_per_class``, ``complete``...).
    """
    reply = httpx.get(
        f"{server.base}/api/projects/{project}/types/{annotation_type}/labels/summary", timeout=WAIT
    )
    return reply.json()


def eventually(check, seconds: float = 20) -> None:
    """Wait until a condition is true (a label is saved a moment after the click that made it).

    Args:
        check: a function without arguments that returns whether the condition holds.
        seconds: how long to wait before failing.
    """
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "the condition did not come true"
        time.sleep(0.2)


def create_project(page, server: ServerInfo, name: str, types: tuple[str, ...] = TYPES) -> None:
    """Create a project with the New project dialog and wait for its Overview.

    Args:
        page: the browser page.
        server: where the application listens.
        name: the name of the project.
        types: the annotation types to tick.
    """
    go(page, server, "/projects")
    page.get_by_role("button", name="Create my first project").or_(
        page.get_by_role("button", name="New project")
    ).first.click()
    page.fill("#np-name", name)
    for annotation_type in types:
        page.locator(f"input[name=np-type][value={annotation_type}]").check()
    page.get_by_role("button", name="Create project").click()
    wait_for_hash(page, "/overview")
