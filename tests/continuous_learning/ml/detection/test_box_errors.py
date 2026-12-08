from continuous_learning.ml.detection.box_errors import (
    DUPLICATE,
    EXTRA,
    KINDS,
    MISSED,
    POOR_FIT,
    WRONG_CLASS,
    classify_errors,
    errors_page,
    kind_counts,
    sort_key,
)
from continuous_learning.ml.detection.box_matching import Detection, ImageBoxes, Reference, match_dataset
from continuous_learning.ml.measure.measure_boxes import image_matches

LEFT = [0.0, 0.0, 0.4, 0.4]
RIGHT = [0.6, 0.6, 0.3, 0.3]
SHIFTED = [0.2, 0.2, 0.4, 0.4]  # IoU with LEFT about 0.14: a poor fit
NEAR = [0.02, 0.0, 0.4, 0.4]  # IoU with LEFT about 0.9


def errors_of(image: ImageBoxes, threshold: float = 0.25) -> list[dict]:
    found = image_matches([image], match_dataset([image]), threshold)[0]
    return classify_errors(image, found)


def test_each_box_gets_one_kind():
    image = ImageBoxes(
        "i",
        [Reference("crack", LEFT), Reference("fray", RIGHT), Reference("dent", [0.0, 0.7, 0.2, 0.2])],
        [
            Detection("crack", LEFT, 0.9),  # the match
            Detection("crack", NEAR, 0.8),  # answers the matched crack again
            Detection("crack", RIGHT, 0.7),  # over the fray: the class is wrong
            Detection("dent", [0.5, 0.0, 0.2, 0.2], 0.6),  # over nothing
        ],
    )
    errors = errors_of(image)
    assert [error["kind"] for error in errors] == [EXTRA, DUPLICATE, WRONG_CLASS, MISSED]
    extra, duplicate, wrong, missed = errors
    assert (extra["prediction"], duplicate["reference"], wrong["truth"]) == (3, 0, "fray")
    assert missed == {"kind": MISSED, "class": "dent", "reference": 2}


def test_a_box_off_its_object_is_a_poor_fit_and_not_also_a_miss():
    image = ImageBoxes("i", [Reference("crack", LEFT)], [Detection("crack", SHIFTED, 0.9)])
    assert [(error["kind"], error.get("reference")) for error in errors_of(image)] == [(POOR_FIT, 0)]


def test_an_extra_box_is_an_error_only_when_the_reference_lists_every_object():
    boxes = [Reference("crack", LEFT)], [Detection("crack", LEFT, 0.9), Detection("crack", RIGHT, 0.9)]
    assert [error["kind"] for error in errors_of(ImageBoxes("i", *boxes))] == [EXTRA]
    assert errors_of(ImageBoxes("i", *boxes, None, False)) == []


def test_counts_and_sort_keys():
    counts = kind_counts([{"kind": MISSED}, {"kind": MISSED}, {"kind": EXTRA}])
    assert counts == {**dict.fromkeys(KINDS, 0), MISSED: 2, EXTRA: 1}
    assert sort_key("worst", counts) == (-3, -2)
    assert sort_key("missed", counts) == (-2, -3) and sort_key("extra", counts) == (-1, -3)


def test_a_page_hides_weaker_boxes_filters_and_never_gives_a_score():
    images = [
        ImageBoxes(
            "a", [Reference("crack", LEFT)], [Detection("crack", LEFT, 0.9), Detection("crack", RIGHT, 0.4)]
        ),
        ImageBoxes("b", [Reference("crack", LEFT), Reference("fray", RIGHT)], []),
        ImageBoxes("c", [Reference("crack", LEFT)], [Detection("crack", LEFT, 0.9)]),
    ]
    levels = {"a": ["likely", "uncertain"], "c": ["likely"]}
    page = errors_page(images, levels, 0.3)
    assert page["total"] == 2 and [row["image_id"] for row in page["images"]] == ["b", "a"]
    assert page["counts_by_kind"][MISSED] == {"boxes": 2, "images": 1}
    first = page["images"][1]
    assert first["model"][1] == {"class": "crack", "bbox": RIGHT, "level": "uncertain"}
    assert "score" not in str(page)
    looking = errors_page(images, levels, 0.5)  # looking only: the weaker box is hidden
    assert looking["total"] == 1 and looking["images"][0]["image_id"] == "b"
    fray = errors_page(images, levels, 0.3, classes={"fray"})
    assert fray["total"] == 1 and fray["images"][0]["counts"][MISSED] == 1
    kinds = errors_page(images, levels, 0.3, kinds={EXTRA}, limit=1)
    assert (
        kinds["total"] == 1 and kinds["counts_by_kind"][MISSED]["boxes"] == 2
    )  # counts before the kind filter
    assert errors_page(images, levels, 0.3, offset=5)["images"] == []
