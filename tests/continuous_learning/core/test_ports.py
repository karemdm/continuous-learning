import socket

from continuous_learning.core.ports import port_in_use


def test_a_port_with_a_listener_is_in_use():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        assert port_in_use("127.0.0.1", listener.getsockname()[1])


def test_a_free_port_is_not_in_use_and_stays_free():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    assert not port_in_use("127.0.0.1", port)
    assert not port_in_use("127.0.0.1", port)
