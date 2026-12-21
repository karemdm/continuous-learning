"""Whether a port can still be listened on, checked before the application starts."""

import os
import socket


def port_in_use(host: str, port: int) -> bool:
    """Tell whether another program already listens on an address.

    It binds the same way a server does (without ``SO_REUSEADDR`` on Windows, where it would let two
    programs share a port) and releases the port at once.

    Args:
        host: the address the server would listen on.
        port: the port the server would listen on.

    Returns:
        True when the address cannot be bound.
    """
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return True
    return False
