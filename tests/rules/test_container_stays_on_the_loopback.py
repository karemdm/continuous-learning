"""The container option never publishes the app, which has no sign-in, beyond the loopback of the host.

The server inside the image listens on every interface (``--host 0.0.0.0``), so the only thing that keeps the
API from the network is how the port is published. ``compose.yaml`` and the ``Dockerfile`` fail here when the
port is published without ``127.0.0.1``, when the port inside and outside differ (the guard of the server
accepts only its own port in the Host header), when the image exposes another port than it serves, when it
runs as root or when its base image is not pinned by digest.
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
SERVICE = COMPOSE["services"]["continuous-learning"]
PORT = re.compile(r"^127\.0\.0\.1:\$\{CL_PORT:-(?P<default>\d+)\}:\$\{CL_PORT:-(?P=default)\}$")


def _env(name: str) -> str:
    return re.search(rf"^\s*{name}=(\S+?)\s*\\?$", DOCKERFILE, re.M).group(1)  # type: ignore[union-attr]


def test_compose_publishes_the_port_on_the_loopback_of_the_host_with_the_same_number_inside():
    published = SERVICE["ports"]
    assert len(published) == 1 and PORT.match(published[0]), published


def test_the_port_of_compose_is_the_one_the_image_serves_and_exposes():
    default = PORT.match(SERVICE["ports"][0]).group("default")  # type: ignore[union-attr]
    assert _env("CONTINUOUS_LEARNING_PORT") == default
    assert re.search(rf"^EXPOSE {default}$", DOCKERFILE, re.M)
    assert SERVICE["environment"]["CONTINUOUS_LEARNING_PORT"] == "${CL_PORT:-" + default + "}"


def test_the_image_runs_as_a_user_that_is_not_root():
    users = re.findall(r"^USER (\S+)$", DOCKERFILE, re.M)
    assert users and users[-1] not in {"root", "0"}


def test_every_base_image_is_pinned_by_digest():
    bases = re.findall(r"^FROM (\S+)", DOCKERFILE, re.M)
    assert bases and all(re.search(r"@sha256:[0-9a-f]{64}$", base) for base in bases), bases
