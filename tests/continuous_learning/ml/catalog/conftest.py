"""Shared helpers of the catalog tests: a local hub that serves one weights file, and its component."""

import hashlib
import threading
from functools import partial
from http.server import ThreadingHTTPServer

import pytest
from tests.conftest import QuietHandler

from continuous_learning.ml.catalog.components import Components

PAYLOAD = b"weights" * 50_000
REVISION = "a" * 40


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
