import io
import json

import numpy as np
import pytest
from PIL import Image

from continuous_learning.data.media import display
from continuous_learning.ml.workers import _embedding
from continuous_learning.ml.workers._common import normalise
from continuous_learning.ml.workers._protocol import Session

MEAN = [0.5, 0.5, 0.5]
STD = [0.25, 0.25, 0.25]


def lines(out):
    return [json.loads(line) for line in out.getvalue().splitlines()]


def encode(batch):
    return normalise(batch.reshape(batch.shape[0], -1)[:, :6] + 1.0)


def prepare(path):
    return _embedding.prepare(path, 14, MEAN, STD, "bilinear")


@pytest.mark.parametrize("top", [255, 4095, 65535])
def test_the_workers_use_the_same_rule(top):
    values = np.linspace(0, top, 64 * 64).reshape(64, 64).astype(np.uint16)
    values[3, 3] = 0
    expected = display.eight_bits(values, sixteen=True)
    assert np.array_equal(_embedding.eight_bits(values, sixteen=True), expected)
    wide = values.astype(np.int32)
    assert np.array_equal(_embedding.eight_bits(wide, False), display.eight_bits(wide, False))


def test_decode_applies_exif_and_gives_rgb_for_grey_and_sixteen_bits(tmp_path, make_image):
    rotated = make_image(tmp_path / "r.jpg", size=(40, 20), orientation=6)
    assert _embedding.decode(str(rotated)).size == (20, 40)
    grey = make_image(tmp_path / "g.png", mode="L")
    assert _embedding.decode(str(grey)).mode == "RGB"
    deep = tmp_path / "d.png"
    Image.fromarray(np.full((8, 8), 65535, dtype=np.uint16)).save(deep)
    assert _embedding.decode(str(deep)).getpixel((0, 0)) == (255, 255, 255)
    small = tmp_path / "i.tif"
    Image.fromarray(np.full((8, 8), 100, dtype=np.int32)).save(small)
    assert _embedding.decode(str(small)).getpixel((0, 0)) == (100, 100, 100)


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_decode_lays_transparency_on_the_background_of_the_screens(tmp_path, mode):
    path = tmp_path / "cut.png"
    image = Image.new("RGBA", (6, 6), (255, 0, 0, 0))
    image.putpixel((3, 3), (0, 0, 255, 255))
    image.putpixel((4, 4), (255, 255, 255, 128))
    if mode == "P":
        palette = image.convert("RGB").convert("P")
        palette.save(path, transparency=palette.getpixel((0, 0)))
    else:
        image.convert(mode).save(path)
    decoded = _embedding.decode(str(path))
    with Image.open(path) as opened:
        shown = display.flatten(opened).convert("RGB")
    assert decoded.getpixel((0, 0)) == display.BACKGROUND
    assert np.array_equal(np.asarray(decoded), np.asarray(shown))


@pytest.mark.parametrize("name", ["d.png", "d.tif"])
def test_decode_stretches_a_twelve_bit_picture(tmp_path, name):
    path = tmp_path / name
    Image.fromarray(np.linspace(0, 4080, 32 * 32).reshape(32, 32).astype(np.uint16)).save(path)
    pixels = np.asarray(_embedding.decode(str(path)))
    assert pixels.max() == 255 and pixels.mean() > 100


def test_a_large_jpeg_is_decoded_at_a_reduced_scale_that_keeps_twice_the_input_side(tmp_path, make_image):
    photo = make_image(tmp_path / "big.jpg", size=(400, 300))
    turned = make_image(tmp_path / "turned.jpg", size=(400, 300), orientation=6)
    flat = make_image(tmp_path / "big.png", size=(400, 300))
    assert _embedding.decode(str(photo)).size == (400, 300)
    assert _embedding.decode(str(photo), 50).size == (200, 150)  # the scale of 1/2 keeps both sides >= 100
    assert _embedding.decode(str(photo), 100).size == (400, 300)  # 1/2 would give 150 < 200: read whole
    assert _embedding.decode(str(turned), 50).size == (150, 200)
    assert _embedding.decode(str(flat), 50).size == (400, 300)  # only a JPEG has a reduced scale
    full = _embedding.preprocess(_embedding.decode(str(photo)), 50, MEAN, STD, "bicubic")
    assert np.abs(_embedding.prepare(str(photo), 50, MEAN, STD, "bicubic") - full).max() < 0.1


def test_shrink_keeps_the_shape_until_the_shorter_side_is_twice_the_input():
    wide = Image.new("RGB", (400, 100))
    assert _embedding.shrink(wide, 25).size == (200, 50)
    assert _embedding.shrink(wide, 50) is wide  # already no more than twice the input: kept
    assert _embedding.shrink(Image.new("RGB", (90, 360)), 15).size == (30, 120)


def test_preprocess_squashes_to_a_normalised_square(tmp_path, make_image):
    path = make_image(tmp_path / "a.jpg", size=(80, 30))
    data = prepare(str(path))
    assert data.shape == (3, 14, 14) and data.dtype == np.float32
    white = Image.new("RGB", (5, 9), (255, 255, 255))
    assert np.allclose(_embedding.preprocess(white, 14, MEAN, STD, "bicubic"), 2.0)


def test_the_writer_cuts_segments_and_announces_them(tmp_path):
    out = io.StringIO()
    writer = _embedding.SegmentWriter(tmp_path / "out", Session("j", out), 3)
    writer.add(["a", "b"], np.eye(2, 4, dtype=np.float32))
    writer.add(["c", "d"], np.eye(2, 4, dtype=np.float32))
    writer.flush()
    writer.flush()
    segments = [line for line in lines(out) if line["type"] == "segment"]
    assert [line["count"] for line in segments] == [3, 1]
    assert np.load(segments[0]["path"]).shape == (3, 4)
    assert json.loads(open(segments[1]["ids_path"]).read()) == ["d"]
    assert (writer.written, writer.segments) == (4, 2)
    assert not list((tmp_path / "out").glob("*.tmp"))
    with pytest.raises(ValueError):
        writer.add(["x"], np.zeros((2, 4), dtype=np.float32))


def test_the_loop_embeds_skips_bad_images_and_reports(tmp_path, make_image):
    images = [{"id": f"i{n}", "path": str(make_image(tmp_path / f"{n}.jpg", seed=n))} for n in range(5)]
    (tmp_path / "bad.jpg").write_bytes(b"not an image")
    images.insert(2, {"id": "bad", "path": str(tmp_path / "bad.jpg")})
    out = io.StringIO()
    session = Session("j", out)
    writer = _embedding.SegmentWriter(tmp_path / "out", session, 4)
    result = _embedding.embed_images(images, encode, prepare, session, writer, 2)
    assert result["embedded"] == 5 and result["skipped"] == ["bad"] and result["total"] == 6
    assert result["images_per_second"] > 0
    kinds = [line["type"] for line in lines(out)]
    assert kinds.count("segment") == 2 and "warning" in kinds
    last = [line for line in lines(out) if line["type"] == "progress"][-1]
    assert (last["done"], last["total"]) == (6, 6)


class CancelDuringFirstBatch:
    """An encoder that creates the cancel file while it embeds."""

    def __init__(self, cancel_file):
        self.cancel_file = cancel_file
        self.calls = []

    def __call__(self, batch):
        self.calls.append(len(batch))
        self.cancel_file.touch()
        return encode(batch)


def test_the_loop_stops_before_the_next_batch_and_keeps_what_was_done(tmp_path, make_image):
    images = [{"id": f"i{n}", "path": str(make_image(tmp_path / f"{n}.jpg", seed=n))} for n in range(6)]
    out = io.StringIO()
    session = Session("j", out, str(tmp_path / "cancel"))
    writer = _embedding.SegmentWriter(tmp_path / "out", session, 100)
    counting = CancelDuringFirstBatch(tmp_path / "cancel")
    result = _embedding.embed_images(images, counting, prepare, session, writer, 2)
    assert counting.calls == [2]
    assert result["embedded"] == 2
    assert [line["count"] for line in lines(out) if line["type"] == "segment"] == [2]


def test_views_are_the_rotations_and_the_mirror_images_of_a_square_batch():
    batch = np.arange(2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4)
    assert len(_embedding.views_of(batch, 1)) == 1 and _embedding.views_of(batch, 1)[0] is batch
    four = _embedding.views_of(batch, 4)
    assert len(four) == 4 and all(view.shape == batch.shape and view.flags.c_contiguous for view in four)
    np.testing.assert_array_equal(four[0], batch)
    np.testing.assert_array_equal(four[1], np.rot90(batch, 1, axes=(2, 3)))
    np.testing.assert_array_equal(four[0], np.rot90(four[3], 1, axes=(2, 3)))
    eight = _embedding.views_of(batch, 8)
    assert len(eight) == 8
    assert len({view.tobytes() for view in eight}) == 8
    with pytest.raises(ValueError):
        _embedding.views_of(batch, 3)


def test_the_mean_over_the_views_does_not_depend_on_the_orientation():
    rng = np.random.default_rng(0)
    batch = rng.normal(size=(3, 3, 8, 8)).astype(np.float32)

    def corner_encoder(images):  # not rotation invariant: it only looks at the top left corner
        return normalise(images[:, :, :2, :2].reshape(len(images), -1))

    plain = _embedding.encode_views(corner_encoder, batch, 1)
    np.testing.assert_allclose(plain, corner_encoder(batch))
    turned = np.ascontiguousarray(np.rot90(batch, 1, axes=(2, 3)))
    assert not np.allclose(corner_encoder(batch), corner_encoder(turned), atol=1e-3)
    for views in (4, 8):
        first = _embedding.encode_views(corner_encoder, batch, views)
        again = _embedding.encode_views(corner_encoder, turned, views)
        np.testing.assert_allclose(first, again, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-5)
        assert first.dtype == np.float32
