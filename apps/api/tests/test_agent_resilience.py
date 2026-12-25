"""Agent 高可用回归：DAG 并行、模型降级/熔断、Token 预算与细粒度工具事件。"""
from __future__ import annotations

import threading
import uuid
from types import SimpleNamespace

import pytest


class _FakeProvider:
    def __init__(self, name: str, response_factory):
        self.model_name = name
        self.base_url = f"fake://{name}"
        self._response_factory = response_factory
        self.calls = 0

    def chat(self, messages, tools=None, tool_choice=None, temperature=None, max_tokens=None):
        self.calls += 1
        return self._response_factory(self.calls, messages, tools)


def test_executor_runs_independent_subtasks_in_parallel(monkeypatch) -> None:
    from app import runtime
    from app.agents.nodes import executor as executor_mod

    barrier = threading.Barrier(2)
    seen: list[str] = []

    def fake_dispatch(agent, state, subtask=None):
        seen.append(subtask["id"])
        barrier.wait(timeout=3)
        return {
            "answer": f"answer-{subtask['id']}",
            "evidence": [{"doc_id": subtask["id"], "block_id": "b1", "quote": "q"}],
            "messages": [], "trace": [],
        }

    monkeypatch.setattr(executor_mod, "dispatch", fake_dispatch)
    monkeypatch.setattr(executor_mod.config, "get_settings",
                        lambda: SimpleNamespace(AGENT_MAX_PARALLEL=2))
    events: list[dict] = []
    token = runtime.start(max_seconds=10, max_tokens=10000, sink=events.append)
    try:
        state = {
            "plan": [
                {"id": "t1", "title": "Task 1", "agent": "rag", "description": "a",
                 "depends_on": [], "status": "pending"},
                {"id": "t2", "title": "Task 2", "agent": "retrieval", "description": "b",
                 "depends_on": [], "status": "pending"},
            ],
            "task_results": {}, "evidence": [],
        }
        out = executor_mod.executor_node(state)
    finally:
        runtime.reset(token)

    assert sorted(seen) == ["t1", "t2"]
    assert out["task_results"]["t1"]["answer"] == "answer-t1"
    assert out["task_results"]["t2"]["answer"] == "answer-t2"
    meta = [t for t in out["trace"] if t.get("node") == "executor"][-1]
    assert meta["parallel"] is True and meta["max_workers"] == 2
    done_ids = {e.get("id") for e in events if e.get("status") == "done"
                and str(e.get("id", "")).startswith("subtask:")}
    assert done_ids == {"subtask:t1", "subtask:t2"}


def test_tool_loop_emits_running_and_done_progress(monkeypatch) -> None:
    from app import runtime
    from app.agents import toolloop
    from app.providers import BaseLLM, ChatResponse
    from app.providers.llm import ResilientLLM

    model = f"fake-tool-{uuid.uuid4().hex[:8]}"

    class ToolThenAnswer(BaseLLM):
        model_name = model
        base_url = "fake://tool-loop"

        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None, tool_choice=None, temperature=None, max_tokens=None):
            self.calls += 1
            if self.calls == 1:
                return ChatResponse(
                    content="", model=self.model_name,
                    tool_calls=[{"id": "call-1", "type": "function",
                                 "function": {"name": "hybrid_search",
                                              "arguments": '{"query":"Transformer","top_k":1}'}}],
                    usage={"prompt_tokens": 5, "completion_tokens": 1},
                )
            return ChatResponse(content="最终结论", model=self.model_name,
                                usage={"prompt_tokens": 3, "completion_tokens": 2})

    monkeypatch.setattr(toolloop.registry, "invoke", lambda name, args, ctx: {
        "ok": True, "tool": name, "data": {"mode": "demo"}, "cited": [],
        "metrics": {"latency_ms": 7},
    })
    events: list[dict] = []
    token = runtime.start(max_seconds=10, max_tokens=10000, sink=events.append)
    try:
        llm = ResilientLLM([ToolThenAnswer()], retries=0, base_delay=0)
        result = toolloop.run_tool_loop(
            llm, [{"role": "user", "content": "q"}],
            [{"type": "function", "function": {"name": "hybrid_search"}}],
            toolloop.RunContext(thread_id="t", user_id="u", trace_id="trace"),
        )
        usage = runtime.current().usage_summary()
    finally:
        runtime.reset(token)

    assert result.final_summary == "最终结论"
    assert result.steps and result.steps[0]["mode"] == "demo"
    assert usage["total_tokens"] == 11
    tool_events = [e for e in events if e.get("id") == "tool:1:1:hybrid_search"]
    assert [e["status"] for e in tool_events] == ["running", "done"]
    assert "证据 0 条" in tool_events[-1]["summary"]


def test_resilient_llm_fallback_circuit_and_budget() -> None:
    from app import runtime
    from app.providers import BaseLLM, ChatResponse
    from app.providers.llm import _BREAKERS, ResilientLLM

    class Bad(BaseLLM):
        model_name = f"bad-{uuid.uuid4().hex[:8]}"
        base_url = f"fake://{model_name}"

        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None, tool_choice=None, temperature=None, max_tokens=None):
            self.calls += 1
            raise RuntimeError("provider unavailable")

    class Good(BaseLLM):
        model_name = f"good-{uuid.uuid4().hex[:8]}"
        base_url = f"fake://{model_name}"

        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None, tool_choice=None, temperature=None, max_tokens=None):
            self.calls += 1
            return ChatResponse(content="ok", model=self.model_name,
                                usage={"prompt_tokens": 4, "completion_tokens": 2})

    bad, good = Bad(), Good()
    retries = ResilientLLM([bad, good], retries=1, base_delay=0)
    events: list[dict] = []
    token = runtime.start(max_seconds=10, max_tokens=1000, sink=events.append)
    try:
        resp = retries.chat([{"role": "user", "content": "hi"}])
        snapshot = runtime.current().snapshot()
    finally:
        runtime.reset(token)
    assert resp.content == "ok"
    assert bad.calls == 2 and good.calls == 1
    assert snapshot["usage"]["total_tokens"] == 6
    assert any(d["kind"] == "model_fallback" for d in snapshot["degraded"])
    assert any(e.get("node") == "model-fallback" for e in events)

    # 连续失败 3 次后第 4 次请求直接跳过熔断中的主 Provider
    _BREAKERS.clear()
    bad2, good2 = Bad(), Good()
    resilient = ResilientLLM([bad2, good2], retries=0, base_delay=0)
    for _ in range(3):
        assert resilient.chat([{"role": "user", "content": "hi"}]).content == "ok"
    assert bad2.calls == 3
    assert resilient.chat([{"role": "user", "content": "hi"}]).content == "ok"
    assert bad2.calls == 3 and good2.calls == 4

    # Token 预算：本次返回保留，但下一次 LLM 调用前必须熔断
    class Expensive(Good):
        model_name = f"expensive-{uuid.uuid4().hex[:8]}"

        def chat(self, messages, tools=None, tool_choice=None, temperature=None, max_tokens=None):
            self.calls += 1
            return ChatResponse(content="expensive", model=self.model_name,
                                usage={"prompt_tokens": 200, "completion_tokens": 50})

    expensive = Expensive()
    budget_llm = ResilientLLM([expensive], retries=0, base_delay=0)
    token = runtime.start(max_seconds=10, max_tokens=100)
    try:
        assert budget_llm.chat([{"role": "user", "content": "hi"}]).content == "expensive"
        with pytest.raises(runtime.BudgetExceeded):
            budget_llm.chat([{"role": "user", "content": "again"}])
    finally:
        runtime.reset(token)
    assert expensive.calls == 1
    _BREAKERS.clear()


def test_run_stream_propagates_live_progress_through_queue(monkeypatch) -> None:
    from types import SimpleNamespace

    from app import runtime
    from app.agents import runner
    from app.memory import memory

    class FakeGraph:
        def stream(self, state, config, stream_mode):
            runtime.emit_phase(
                node="tool:hybrid_search", label="调用工具 · hybrid_search",
                summary="running", status="running", step_id="tool:1",
            )
            runtime.emit_phase(
                node="tool:hybrid_search", label="工具 · hybrid_search",
                summary="完成 · 证据 1 条", status="done", step_id="tool:1",
            )
            yield {"supervisor": {"route": "clarify", "confidence": 1.0,
                                  "intent": "greeting", "route_reason": "test", "trace": []}}
            yield {"responder": {"answer": "你好", "trace": []}}

        def get_state(self, config):
            return SimpleNamespace(values={
                "route": "clarify", "complexity": "simple", "confidence": 1.0,
                "intent": "greeting", "route_reason": "test", "plan": [],
                "task_results": {}, "answer": "你好", "verify": {}, "evidence": [], "trace": [],
            })

    monkeypatch.setattr(runner, "get_graph", lambda: FakeGraph())
    monkeypatch.setattr(runner, "_persist_run", lambda result: None)
    thread_id = f"pytest-live-{uuid.uuid4().hex[:8]}"
    try:
        events = list(runner.run_stream("hi", thread_id=thread_id, user_id="pytest"))
        kinds = [k for k, _ in events]
        assert "phase" in kinds and kinds[-1] == "result"
        tool_events = [data for kind, data in events if kind == "phase"
                       and data.get("id") == "tool:1"]
        assert [e["status"] for e in tool_events] == ["running", "done"]
        result = events[-1][1]
        assert result["answer"] == "你好"
        assert "usage" in result and "budget" in result
        assert result["budget"]["within_budget"] is True
    finally:
        memory.clear(thread_id)
