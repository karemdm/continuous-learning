import dataclasses
import hashlib
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from tests.continuous_learning.ml.catalog.conftest import PAYLOAD, REVISION, catalogue

from continuous_learning.core import disk_space
from continuous_learning.core.download import CHUNK, DownloadCancelled
from continuous_learning.core.errors_install import WeightsChecksumMismatch, WeightsDownloadFailed
from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.core.errors_projects import DiskSpaceLow
from continuous_learning.ml.catalog import weights
from continuous_learning.ml.catalog.code import Code, CodeFile, code_folder, code_ready
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import (
    ensure_code,
    ensure_weights,
    is_cached,
    missing_weights,
    model_name,
    require_code_consent,
    require_consent,
    require_consent_all,
    weights_path,
)
from continuous_learning.ml.detection.text_files import default_owl_text, text_parts


class EndlessHandler(BaseHTTPRequestHandler):
    """Answers every address with an endless body, or with a redirect for ``/away`` and ``/near``."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.startswith(("/away", "/near")):
            self.send_response(302)
            here = f"http://127.0.0.1:{self.server.server_address[1]}"
            target = (
                "http://example.invalid/model.bin" if self.path.startswith("/away") else here + "/endless"
            )
            self.send_header("Location", target)
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.server.sent = 0
        try:
            while self.server.sent < 50 * CHUNK:
                self.wfile.write(b"x" * CHUNK)
                self.server.sent += CHUNK
        except OSError:
            pass


@pytest.fixture
def endless():
    server = ThreadingHTTPServer(("127.0.0.1", 0), EndlessHandler)
    server.sent = 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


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


def test_the_licence_of_a_research_only_family_is_asked_before_the_download_and_not_again_after_it(
    tmp_path, component_kit, hub
):
    component, variant = catalogue(tmp_path, component_kit)
    terms = "https://example.org/licence"
    with pytest.raises(WeightsConsentRequired) as raised:
        require_consent_all(tmp_path / "ws", [(component, variant)], False, terms)
    assert raised.value.params["licence_url"] == terms
    ensure_weights(tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, hub)
    require_consent_all(
        tmp_path / "ws", [(component, variant)], False, terms
    )  # accepted once: nothing to ask


def test_a_file_that_is_not_the_pinned_one_is_deleted(tmp_path, component_kit, hub):
    component, variant = catalogue(tmp_path, component_kit, sha="c" * 64)
    with pytest.raises(WeightsChecksumMismatch):
        ensure_weights(tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, hub)
    assert list((tmp_path / "ws" / "cache" / "weights").iterdir()) == []
    component, variant = catalogue(tmp_path / "2", component_kit, size=len(PAYLOAD) + 1)
    with pytest.raises(WeightsChecksumMismatch) as raised:
        ensure_weights(tmp_path / "ws2", component, variant, True, lambda *_: None, lambda: False, hub)
    assert "bytes" in raised.value.params["found"]


def test_a_network_failure_keeps_nothing(tmp_path, component_kit, hub):
    component, variant = catalogue(tmp_path, component_kit)
    with pytest.raises(WeightsDownloadFailed) as raised:
        ensure_weights(
            tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, hub + "/missing"
        )
    assert raised.value.params["component"] == model_name(component, variant)  # the name, not the id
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


def test_a_research_only_family_asks_to_accept_its_licence_even_with_permissive_components(tmp_path):
    components = Components()
    for family_id in ("sem-finetune-segformer", "sem-matching-matcher"):
        family = Families().get(family_id)
        parts = variant_parts(components, family.variants[0])
        terms = family.research_terms()
        assert terms.startswith("https://github.com/")
        with pytest.raises(WeightsConsentRequired) as raised:
            require_consent_all(tmp_path, parts, False, terms)
        assert raised.value.params["non_commercial"] is True
        assert raised.value.params["licence_url"] == terms
    assert Families().get("det-matching-ntt").research_terms() == ""


def test_an_endless_body_stops_at_the_expected_size_and_keeps_nothing(tmp_path, component_kit, endless):
    component, variant = catalogue(tmp_path, component_kit)
    base = f"http://127.0.0.1:{endless.server_address[1]}"
    with pytest.raises(WeightsChecksumMismatch) as raised:
        ensure_weights(tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, base)
    assert int(raised.value.params["found"].split()[0]) <= len(PAYLOAD) + CHUNK
    assert list((tmp_path / "ws" / "cache" / "weights").iterdir()) == []
    assert endless.sent < 50 * CHUNK  # the reading stopped long before the server ran out


def test_a_redirect_off_the_allowed_hosts_fails_and_one_within_the_origin_is_followed(
    tmp_path, component_kit, endless
):
    component, variant = catalogue(tmp_path, component_kit)
    base = f"http://127.0.0.1:{endless.server_address[1]}"
    with pytest.raises(WeightsDownloadFailed):
        ensure_weights(
            tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, base + "/away"
        )
    with pytest.raises(WeightsChecksumMismatch):  # followed to the endless body, then stopped by its size
        ensure_weights(
            tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, base + "/near"
        )
    assert list((tmp_path / "ws" / "cache" / "weights").iterdir()) == []


CODE_FILES = {"LICENSE.md": b"non-commercial", "engine/net.py": b"class Net: pass\n"}


def with_code(tmp_path, kit, hub, sha=None):
    """The test component with model code served by ``hub`` under ``code/<commit>``."""
    for name, data in CODE_FILES.items():
        target = tmp_path / "hub" / "code" / REVISION / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    files = tuple(
        CodeFile(name, sha or hashlib.sha256(data).hexdigest(), len(data))
        for name, data in CODE_FILES.items()
    )
    code = Code(f"{hub}/code", REVISION, "Net License", "LICENSE.md", True, files)
    component, variant = catalogue(tmp_path, kit)
    return dataclasses.replace(component, code=code), variant


def test_one_consent_covers_the_code_and_the_weights_and_names_the_non_commercial_licence(
    tmp_path, component_kit, hub
):
    component, variant = with_code(tmp_path, component_kit, hub)
    with pytest.raises(WeightsConsentRequired) as raised:
        require_consent(tmp_path / "ws", component, variant, False)
    params = raised.value.params
    assert params["bytes"] == len(PAYLOAD) + sum(len(data) for data in CODE_FILES.values())
    assert params["licence"] == "Apache-2.0, Net License" and params["non_commercial"] is True
    assert params["licence_url"].endswith(f"/blob/{REVISION}/LICENSE.md")
    assert not (tmp_path / "ws").exists()


def test_a_consented_download_fetches_the_code_file_by_file_and_then_needs_no_consent(
    tmp_path, component_kit, hub
):
    component, variant = with_code(tmp_path, component_kit, hub)
    root = tmp_path / "ws"
    ensure_weights(root, component, variant, True, lambda *_: None, lambda: False, hub)
    folder = code_folder(root, component.id, component.code)
    assert (folder / "engine" / "net.py").read_bytes() == CODE_FILES["engine/net.py"]
    assert code_ready(root, component.id, component.code)
    require_code_consent(root, [(component, variant)], False)
    assert ensure_code(root, component, False, lambda *_: None, lambda: False) == folder


def test_a_version_with_its_own_weights_still_needs_consent_for_missing_code(tmp_path, component_kit, hub):
    component, variant = with_code(tmp_path, component_kit, hub)
    with pytest.raises(WeightsConsentRequired) as raised:
        require_code_consent(tmp_path / "ws", [(component, variant)], False)
    assert raised.value.params["bytes"] == sum(len(data) for data in CODE_FILES.values())
    with pytest.raises(WeightsConsentRequired):
        ensure_code(tmp_path / "ws", component, False, lambda *_: None, lambda: False)


def test_a_code_file_that_is_not_the_pinned_one_is_refused_and_not_kept(tmp_path, component_kit, hub):
    component, _ = with_code(tmp_path, component_kit, hub, sha="d" * 64)
    with pytest.raises(WeightsChecksumMismatch):
        ensure_code(tmp_path / "ws", component, True, lambda *_: None, lambda: False)
    assert not code_ready(tmp_path / "ws", component.id, component.code)
    assert not list((tmp_path / "ws").rglob("*.part"))


def test_a_download_that_would_not_fit_is_refused_before_any_byte(tmp_path, component_kit, hub, monkeypatch):
    component, variant = catalogue(tmp_path, component_kit)
    monkeypatch.setattr(disk_space, "free_bytes", lambda _: disk_space.MIN_FREE_BYTES + len(PAYLOAD) - 1)
    with pytest.raises(DiskSpaceLow):
        require_consent_all(tmp_path / "ws", [(component, variant)], True)
    with pytest.raises(DiskSpaceLow):
        ensure_weights(tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, hub)
    assert not (tmp_path / "ws" / "cache" / "weights").exists()


def test_the_consent_names_the_components_as_the_person_knows_them(tmp_path):
    parts = variant_parts(Components(), Families().get("det-matching-ntt").variants[0])
    with pytest.raises(WeightsConsentRequired) as raised:
        require_consent_all(tmp_path, parts, consent=False)
    label = raised.value.params["label"]
    assert label.count(" + ") == 1 and "dinov2" not in label and "vits14" not in label


@pytest.mark.parametrize(
    ("component", "variant", "name"),
    [
        ("siglip2", "vitb16", "SigLIP 2 ViT-B/16"),
        ("dinov2", "vits14", "DINOv2 ViT-S/14"),
        ("pe", None, "Perception Encoder Core ViT-T/16 384"),
        ("bioclip", "bioclip-vitb16", "BioCLIP ViT-B/16"),
        ("tips", "tipsv1-s14", "TIPS S/14"),
    ],
)
def test_a_model_is_named_with_its_size_never_by_the_size_alone(component, variant, name):
    found = Components().get(component)
    chosen = next(item for item in found.variants if variant in (None, item.id))
    assert model_name(found, chosen) == name


def test_the_sizes_of_a_settled_folder_are_kept_until_a_file_comes_or_goes(tmp_path, monkeypatch):
    (tmp_path / "a.pt").write_bytes(b"xy")
    (tmp_path / "sub").mkdir()  # a folder is not a file
    os.utime(tmp_path, ns=(0, 10**18))  # settled long ago
    assert weights.folder_sizes(tmp_path) == {"a.pt": 2}
    monkeypatch.setattr(weights.os, "scandir", None)  # a second listing would fail
    assert weights.folder_sizes(tmp_path) == {"a.pt": 2}
    monkeypatch.undo()
    (tmp_path / "a.pt").unlink()  # the folder changes: listed again, and not kept while it is this recent
    assert weights.folder_sizes(tmp_path) == {}
    (tmp_path / "b.pt").write_bytes(b"x")
    assert weights.folder_sizes(tmp_path) == {"b.pt": 1}
    assert weights.folder_sizes(tmp_path / "none") == {}


def test_the_consent_names_only_the_files_still_missing_in_words_a_person_reads(tmp_path):
    parts = text_parts(Components(), default_owl_text(), "base", "cpu")
    cached = weights_path(tmp_path, *parts[0])
    cached.parent.mkdir(parents=True)
    with cached.open("wb") as file:
        file.truncate(parts[0][1].weights.bytes)  # the weights are there with their pinned size
    assert missing_weights(tmp_path, parts) == list(parts[1:])
    with pytest.raises(WeightsConsentRequired) as raised:
        require_consent_all(tmp_path, parts, consent=False)
    assert raised.value.params["variant"] == "text-vocab + text-merges"
    assert raised.value.params["label"] == "OWLv2 text tokenizer"
