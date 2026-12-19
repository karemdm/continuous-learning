"""Helpers of the export tests: a YOLO folder with random boxes to import and export again."""

import random

BOX_SIZE = (97, 53)  # odd sizes, so the pixel coordinates are never round numbers


NAMES = ["Crack", "Free", "Blow"]


def relative_boxes(seed):
    """Boxes with six decimals, as the label store keeps them (``[x, y, w, h]``)."""
    rng = random.Random(seed)
    return [
        (
            rng.randrange(3),
            tuple(round(rng.uniform(0.0, 0.7), 6) for _ in range(2))
            + tuple(round(rng.uniform(0.06, 0.25), 6) for _ in range(2)),
        )
        for _ in range(rng.randrange(1, 4))
    ]


def build_yolo(root, make_image, count=6, unlabeled=False):
    """A YOLO folder: ``count`` images with random boxes, one with an empty label file.

    With ``unlabeled`` it also has an image with no label file, which an import leaves out.
    """
    expected = {}
    for number in range(count):
        name = f"img{number}"
        make_image(root / "images" / f"{name}.jpg", seed=number + 1, size=BOX_SIZE)
        boxes = [] if number == 1 else relative_boxes(number)
        lines = [f"{c} {x + w / 2:.7f} {y + h / 2:.7f} {w:.6f} {h:.6f}" for c, (x, y, w, h) in boxes]
        (root / "labels").mkdir(exist_ok=True)
        (root / "labels" / f"{name}.txt").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        expected[f"{name}.jpg"] = sorted((NAMES[c], tuple(box)) for c, box in boxes)
    if unlabeled:
        make_image(root / "images" / "nolabel.jpg", seed=99, size=BOX_SIZE)
    (root / "classes.txt").write_text("".join(f"{name}\n" for name in NAMES), encoding="utf-8")
    return expected
