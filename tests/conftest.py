import socket

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail any test that tries to open a network connection."""

    def guard(*args, **kwargs):
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


@pytest.fixture
def item():
    return {
        "id": "Q1",
        "question": "Which gas do plants absorb from the air?",
        "labels": ["A", "B", "C", "D"],
        "choices": ["oxygen", "carbon dioxide", "nitrogen", "helium"],
        "answer": "B",
    }
