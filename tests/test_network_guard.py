"""Il blocco di rete del conftest: loopback bloccato salvo marker `local_server`."""
import socket

import pytest
from conftest import NetworkBlockedError


def test_loopback_blocked_by_default():
    s = socket.socket()
    try:
        with pytest.raises(NetworkBlockedError):
            s.connect(("127.0.0.1", 7687))
    finally:
        s.close()
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("localhost", 7687)


def test_external_host_blocked_by_default():
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("example.com", 443)


@pytest.mark.local_server
def test_loopback_allowed_with_local_server_marker():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))  # porta effimera propria, mai Neo4j
    srv.listen(1)
    cli = socket.socket()
    try:
        cli.connect(("127.0.0.1", srv.getsockname()[1]))
    finally:
        cli.close()
        srv.close()


@pytest.mark.local_server
def test_external_host_still_blocked_with_local_server_marker():
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("example.com", 443)
