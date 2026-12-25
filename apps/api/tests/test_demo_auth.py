"""公网演示 Basic Auth 的行为测试。"""
from __future__ import annotations

import base64

from fastapi.testclient import TestClient


def _header(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def test_basic_auth_parser_rejects_malformed_values() -> None:
    from app.server import _basic_auth_ok

    assert _basic_auth_ok(_header("judge", "secret"), "judge", "secret") is True
    assert _basic_auth_ok(_header("judge", "secret"), "judge", "wrong") is False
    assert _basic_auth_ok(_header("other", "secret"), "judge", "secret") is False
    assert _basic_auth_ok("Bearer abc", "judge", "secret") is False
    assert _basic_auth_ok("Basic !!!", "judge", "secret") is False
    assert _basic_auth_ok("Basic " + base64.b64encode(b"no-colon").decode(), "judge", "secret") is False


def test_public_demo_auth_middleware_is_opt_in(monkeypatch) -> None:
    from app import server
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "PUBLIC_DEMO_USER", "")
    monkeypatch.setattr(settings, "PUBLIC_DEMO_PASSWORD", "")

    with TestClient(server.app) as client:
        assert client.get("/").status_code == 200

        monkeypatch.setattr(settings, "PUBLIC_DEMO_USER", "judge")
        monkeypatch.setattr(settings, "PUBLIC_DEMO_PASSWORD", "secret")

        health = client.get("/health")
        assert health.status_code == 200

        denied = client.get("/")
        assert denied.status_code == 401
        assert denied.headers["www-authenticate"].startswith("Basic ")

        assert client.get("/", headers={"Authorization": _header("judge", "bad")}).status_code == 401
        allowed = client.get("/", headers={"Authorization": _header("judge", "secret")})
        assert allowed.status_code == 200
        assert "Research Assistant" in allowed.text
