import hashlib
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from continuous_learning.core.errors_install import (
    WeightsChecksumMismatch,
    WeightsDownloadFailed,
    WeightsHostRefused,
)
from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import (
    DownloadCancelled,
    ensure_weights,
    is_cached,
    missing_weights,
    require_consent,
    require_consent_all,
    weights_path,
)

PAYLOAD = b"weights" * 50_000
REVISION = "a" * 40


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class PageHandler(QuietHandler):
    """A host that answers every file with a web page, as Google Drive does past its quota."""

    def guess_type(self, path):
        return "text/html"


@pytest.fixture
def page_hub(tmp_path):
    folder = tmp_path / "pages" / "org" / "net" / "resolve" / REVISION
    folder.mkdir(parents=True)
    (folder / "model.bin").write_bytes(b"<!DOCTYPE html><html><body>Quota exceeded</body></html>")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(PageHandler, directory=str(tmp_path / "pages")))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def hub(tmp_path):
    folder = tmp_path / "hub" / "org" / "net" / "resolve" / REVISION
    folder.mkdir(parents=True)
    (folder / "model.bin").write_bytes(PAYLOAD)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(tmp_path / "hub")))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def catalogue(tmp_path, kit, sha=None, size=None):
    weights = {
        "file": "model.bin",
        "repo": "org/net",
        "revision": REVISION,
        "sha256": sha or hashlib.sha256(PAYLOAD).hexdigest(),
        "bytes": size or len(PAYLOAD),
        "licence": "Apache-2.0",
    }
    component = Components((kit.write(tmp_path / "c", weights),)).get("fakenet")
    return component, component.variant("tiny")


def test_without_consent_nothing_is_downloaded(tmp_path, component_kit, hub):
    component, variant = catalogue(tmp_path, component_kit)
    with pytest.raises(WeightsConsentRequired) as raised:
        ensure_weights(tmp_path / "ws", component, variant, False, lambda *_: None, lambda: False, hub)
    assert raised.value.params["bytes"] == len(PAYLOAD)
    assert raised.value.params["licence"] == "Apache-2.0"
    assert not (tmp_path / "ws").exists()


def test_a_consented_download_is_verified_cached_and_not_repeated(tmp_path, component_kit, hub):
    component, variant = catalogue(tmp_path, component_kit)
    seen = []
    path = ensure_weights(
        tmp_path / "ws", component, variant, True, lambda d, t: seen.append((d, t)), lambda: False, hub
    )
    assert path == weights_path(tmp_path / "ws", component, variant)
    assert path.name.startswith("fakenet-tiny-") and path.read_bytes() == PAYLOAD
    assert seen[-1] == (len(PAYLOAD), len(PAYLOAD))
    assert is_cached(tmp_path / "ws", component, variant)
    require_consent(tmp_path / "ws", component, variant, False)  # cached: no consent needed any more
    assert (
        ensure_weights(tmp_path / "ws", component, variant, False, lambda *_: None, lambda: False, "http://x")
        == path
    )


def test_a_file_that_is_not_the_pinned_one_is_deleted(tmp_path, component_kit, hub):
    component, variant = catalogue(tmp_path, component_kit, sha="c" * 64)
    with pytest.raises(WeightsChecksumMismatch):
        ensure_weights(tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, hub)
    assert list((tmp_path / "ws" / "cache" / "weights").iterdir()) == []
    component, variant = catalogue(tmp_path / "2", component_kit, size=len(PAYLOAD) + 1)
    with pytest.raises(WeightsChecksumMismatch) as raised:
        ensure_weights(tmp_path / "ws2", component, variant, True, lambda *_: None, lambda: False, hub)
    assert "bytes" in raised.value.params["found"]


def test_a_web_page_instead_of_the_file_is_refused_and_nothing_is_kept(tmp_path, component_kit, page_hub):
    component, variant = catalogue(tmp_path, component_kit)
    with pytest.raises(WeightsHostRefused) as raised:
        ensure_weights(tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, page_hub)
    assert raised.value.code == "weights_host_refused"
    assert raised.value.params == {"component": component.id, "host": "127.0.0.1"}
    assert list((tmp_path / "ws" / "cache" / "weights").iterdir()) == []
    assert not is_cached(tmp_path / "ws", component, variant)


def test_a_network_failure_keeps_nothing(tmp_path, component_kit, hub):
    component, variant = catalogue(tmp_path, component_kit)
    with pytest.raises(WeightsDownloadFailed):
        ensure_weights(
            tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, hub + "/missing"
        )
    assert list((tmp_path / "ws" / "cache" / "weights").iterdir()) == []


def test_a_cancel_stops_the_download_and_removes_the_partial_file(tmp_path, component_kit, hub):
    component, variant = catalogue(tmp_path, component_kit)
    with pytest.raises(DownloadCancelled):
        ensure_weights(tmp_path / "ws", component, variant, True, lambda *_: None, lambda: True, hub)
    assert list((tmp_path / "ws" / "cache" / "weights").iterdir()) == []


def test_a_component_without_weights_needs_nothing(tmp_path, fake_components):
    component = fake_components.get("fakenet")
    variant = component.variant("tiny")
    assert weights_path(tmp_path, component, variant) is None
    assert is_cached(tmp_path, component, variant)
    require_consent(tmp_path, component, variant, False)
    assert ensure_weights(tmp_path, component, variant, False, lambda *_: None, lambda: False) is None


def test_one_consent_covers_the_weights_of_every_component_of_a_variant(tmp_path):
    components = Components()
    family = Families().get("det-matching-ntt")
    parts = variant_parts(components, family.variants[0])
    assert [(component.id, variant.id) for component, variant in parts] == [
        ("sam21", "tiny"),
        ("dinov2", "vits14"),
    ]
    assert missing_weights(tmp_path, parts) == list(parts)
    with pytest.raises(WeightsConsentRequired) as raised:
        require_consent_all(tmp_path, parts, consent=False)
    assert raised.value.params["component"] == "sam21 + dinov2"
    require_consent_all(tmp_path, parts, consent=True)
    require_consent_all(tmp_path, (), consent=False)
