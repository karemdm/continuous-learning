"""The model code a component downloads on demand: its ``code`` block, its folder and when it is ready."""

import pytest

from continuous_learning.ml.catalog.code import CodeError, code_folder, code_ready, parse_code
from continuous_learning.ml.catalog.components import Components
from continuous_learning.paths import PACKAGE_DIR

COMMIT = "b" * 40


def block(**changes) -> dict:
    files = [
        {"path": "LICENSE.md", "sha256": "1" * 64, "bytes": 3},
        {"path": "engine/deim/net.py", "sha256": "2" * 64, "bytes": 5},
    ]
    code = {
        "source": "https://raw.githubusercontent.com/org/net",
        "revision": COMMIT,
        "licence": "Net License",
        "licence_file": "LICENSE.md",
        "non_commercial": True,
        "files": files,
    }
    return {"code": {**code, **changes}}


def test_a_component_without_a_code_block_has_no_code():
    assert parse_code({}) is None


def test_a_code_block_gives_the_pinned_addresses_the_size_and_the_hashes_of_the_python_files():
    code = parse_code(block())
    assert code.bytes == 8 and code.non_commercial is True
    assert code.url(code.files[1]) == f"https://raw.githubusercontent.com/org/net/{COMMIT}/engine/deim/net.py"
    assert code.licence_url() == f"https://github.com/org/net/blob/{COMMIT}/LICENSE.md"
    assert code.hashes() == {"engine/deim/net.py": "2" * 64}


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"source": "https://example.com/org/net"}, "code.source"),
        ({"revision": "main"}, "code.revision"),
        ({"licence": ""}, "code.licence"),
        ({"non_commercial": "yes"}, "code.non_commercial"),
        ({"files": []}, "code.files"),
        ({"files": [{"path": "../x.py", "sha256": "1" * 64, "bytes": 1}]}, "code.files.path"),
        ({"files": [{"path": "x.py", "sha256": "z", "bytes": 1}]}, "code.files.sha256"),
        ({"files": [{"path": "x.py", "sha256": "1" * 64, "bytes": 0}]}, "code.files.bytes"),
        ({"licence_file": "NOTICE.md"}, "code.licence_file"),
    ],
)
def test_a_code_block_that_breaks_the_contract_is_refused_naming_the_field(changes, field):
    with pytest.raises(CodeError, match=field):
        parse_code(block(**changes))


def test_the_code_is_ready_only_when_every_file_is_there_with_its_size(tmp_path):
    code = parse_code(block())
    folder = code_folder(tmp_path, "net", code)
    assert folder == tmp_path / "cache" / "code" / "net-bbbbbbbb"
    assert not code_ready(tmp_path, "net", code)
    (folder / "engine" / "deim").mkdir(parents=True)
    (folder / "LICENSE.md").write_bytes(b"abc")
    (folder / "engine" / "deim" / "net.py").write_bytes(b"1234")
    assert not code_ready(tmp_path, "net", code)  # one byte short
    (folder / "engine" / "deim" / "net.py").write_bytes(b"12345")
    assert code_ready(tmp_path, "net", code) and code_ready(tmp_path, "other", None)


def test_the_deimv2_code_is_pinned_downloaded_on_demand_and_never_shipped():
    code = Components().get("deimv2").code
    assert code is not None and code.non_commercial is True and len(code.revision) == 40
    assert code.source == "https://raw.githubusercontent.com/Intellindust-AI-Lab/DEIMv2"
    assert code.licence_file == "LICENSE.md" and len(code.hashes()) == len(code.files) - 1
    assert not (PACKAGE_DIR / "ml" / "workers" / "deimv2").exists()
