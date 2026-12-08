from continuous_learning.data.media.image_ingest import ImageIngest
from continuous_learning.data.media.image_store import ImageStore
from continuous_learning.data.media.images import Images


def test_images_has_the_store_and_the_ingest():
    assert issubclass(Images, (ImageStore, ImageIngest))
    for name in ("load", "remove", "ingest", "ingest_uploads"):
        assert callable(getattr(Images, name))
