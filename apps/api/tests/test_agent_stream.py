"""Agent 流式输出契约测试：阶段事件、答案分片与最终结果必须形成可审计闭环。"""
from __future__ import annotations

import uuid

from fastapi.testclient import TestClient


def _thread_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def test_run_stream_emits_phases_tokens_and_result(monkeypatch) -> None:
    from app.agents import run_stream, runner
    from app.memory import memory

    monkeypatch.setattr(runner, "_persist_run", lambda result: None)
    thread_id = _thread_id("pytest-stream")
    try:
        events = list(run_stream("你好", thread_id=thread_id, user_id="pytest"))
        kinds = [kind for kind, _ in events]
        phases = [data for kind, data in events if kind == "phase"]
        nodes = [phase.get("node") for phase in phases]

        assert kinds[0] == "phase"
        assert phases[0]["node"] == "queued"
        assert "supervisor" in nodes
        assert "responder" in nodes
        assert kinds.count("token") >= 2

        token_text = "".join(
            str(data.get("text", "")) for kind, data in events if kind == "token"
        )
        kind, result = events[-1]
        assert kind == "result"
        assert result["status"] == "ok"
        assert result["thread_id"] == thread_id
        assert token_text == result["answer"]
    finally:
        memory.clear(thread_id)


def test_chat_stream_endpoint_returns_sse(monkeypatch) -> None:
    from app.agents import runner
    from app.memory import memory
    from app.server import app

    monkeypatch.setattr(runner, "_persist_run", lambda result: None)
    thread_id = _thread_id("pytest-sse")
    try:
        with TestClient(app) as client:
            response = client.post(
                "/chat/stream",
                json={"query": "你好", "thread_id": thread_id, "user_id": "pytest"},
            )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = response.text
        assert "event: phase" in body
        assert "event: token" in body
        assert "event: result" in body
        assert '"status":"ok"' in body
    finally:
        memory.clear(thread_id)
