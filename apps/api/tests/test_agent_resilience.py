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


def test_compact_tool_result_avoids_context_bloat() -> None:
    import json

    from app.agents.toolloop import _compact_tool_result

    long_quote = "evidence " * 500
    env = {
        "ok": True,
        "tool": "hybrid_search",
        "data": {
            "query": "Transformer BERT",
            "mode": "library",
            "hits": [{
                "doc_id": "p1", "block_id": "b1", "page": 2, "score": 0.9,
                "quote": long_quote, "bbox": [1, 2, 3, 4],
                "meta": {"title": "Paper One"},
            }],
            "diagnostics": {"stages": {"dense_hits": 5}},
            "warnings": [],
        },
        "cited": [{
            "doc_id": "p1", "block_id": "b1", "page": 2,
            "quote": long_quote, "meta": {"title": "Paper One"},
        }],
        "metrics": {"top_k": 1},
    }
    compact = _compact_tool_result(env, "hybrid_search")

    assert compact["cited"] == ["p1#b1"]
    assert compact["data"]["hits"][0]["doc_id"] == "p1"
    assert len(compact["data"]["hits"][0]["quote"]) <= 520
    assert "bbox" not in compact["data"]["hits"][0]
    assert len(json.dumps(compact, ensure_ascii=False)) < len(json.dumps(env, ensure_ascii=False)) // 2


def test_budget_exhausted_routes_to_responder() -> None:
    from app import runtime
    from app.agents.nodes import gates

    token = runtime.start(max_seconds=10, max_tokens=10, key="budget-route")
    try:
        try:
            runtime.current().record_usage({"prompt_tokens": 20, "completion_tokens": 0})
        except runtime.BudgetExceeded:
            pass
        state = {"run_id": "budget-route", "verify": {"passed": False, "issues": ["x"]}}
        assert gates.route_after_verifier(state) == "responder"
        assert gates.route_after_reflector(state) == "responder"
    finally:
        runtime.reset(token)


def test_verify_node_marks_budget_exhausted(monkeypatch) -> None:
    from app import runtime
    from app.agents.nodes import gates

    monkeypatch.setattr(gates, "quote_exists_batch", lambda items: [True] * len(items))
    monkeypatch.setattr(gates, "get_llm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("budget should skip model review")))
    token = runtime.start(max_seconds=10, max_tokens=10, key="budget-verify")
    try:
        try:
            runtime.current().record_usage({"prompt_tokens": 20, "completion_tokens": 0})
        except runtime.BudgetExceeded:
            pass
        state = {
            "run_id": "budget-verify",
            "route": "rag",
            "answer": "Transformer 使用自注意力 [[ev:p1#b1]]。",
            "evidence": [{"doc_id": "p1", "block_id": "b1", "page": 2, "quote": "Transformer uses self-attention."}],
            "attachment_context": "",
        }
        out = gates.verify_node(state)
        assert out["verify"]["passed"] is False
        assert any("预算" in issue for issue in out["verify"]["issues"])
    finally:
        runtime.reset(token)


def test_phase_summary_reads_nested_verify_payload() -> None:
    from app.agents.runner import _phase_summary

    summary = _phase_summary("verifier", {
        "verify": {"passed": False, "evidence_coverage": 0.5, "issues": ["a", "b"]},
        "trace": [],
    })
    assert "发现 2 个待修正问题" in summary
    assert "50%" in summary


def test_run_stream_recovers_budget_as_partial(monkeypatch) -> None:
    from app import runtime
    from app.agents import runner
    from app.memory import memory

    class BudgetGraph:
        def stream(self, state, config, stream_mode):
            raise runtime.BudgetExceeded("超出单轮 Token 预算 10")

        def get_state(self, config):
            return SimpleNamespace(values={
                "route": "planner", "complexity": "composite", "confidence": 0.9,
                "intent": "comparison", "route_reason": "test",
                "plan": [{"id": "t1", "title": "检索证据", "agent": "rag", "status": "done"}],
                "task_results": {"t1": {"title": "检索证据", "answer": "已有部分结论 [[ev:p1#b1]]"}},
                "answer": "已有部分结论 [[ev:p1#b1]]",
                "verify": {"passed": False, "issues": []},
                "evidence": [{"doc_id": "p1", "block_id": "b1", "page": 1,
                              "quote": "Transformer uses attention.", "meta": {"title": "Paper"}}],
                "trace": [],
            })

    monkeypatch.setattr(runner, "get_graph", lambda: BudgetGraph())
    monkeypatch.setattr(runner, "_persist_run", lambda result: None)
    thread_id = f"pytest-partial-{uuid.uuid4().hex[:8]}"
    try:
        events = list(runner.run_stream("对比 Transformer 与 BERT 并生成综述", thread_id=thread_id, user_id="pytest"))
        result = events[-1][1]
        assert events[-1][0] == "result"
        assert result["status"] == "partial"
        assert result["verify"]["passed"] is False
        assert "警告" in result["answer"] and "预算" in result["answer"]
        assert "[[ev:p1#b1]]" in result["answer"]
    finally:
        memory.clear(thread_id)

def test_planner_uses_real_library_context_and_lean_compare_plan(monkeypatch) -> None:
    from app.agents.nodes import planner
    from app.providers import llm as llm_module
    from app.providers.llm import _mock_plan

    monkeypatch.setattr(llm_module, "get_llm", lambda **kwargs: SimpleNamespace(chat_json=lambda *a, **k: _mock_plan("x")))
    state = {
        "query": "对比 Transformer 与 BERT 并生成综述",
        "route": "planner",
        "route_reason": "test",
        "literature": {
            "doc_ids": ["p1"],
            "doc_count": 1,
            "titles": {"p1": "Attention Is All You Need"},
            "papers": [{"doc_id": "p1", "title": "Attention Is All You Need", "year": 2017}],
        },
    }
    out = planner.planner_node(state)
    assert out["trace"][0]["source"] == "lean_compare_survey"
    assert len(out["plan"]) == 2
    assert out["plan"][0]["agent"] == "rag"
    assert out["plan"][1]["agent"] == "writing"
    assert "doc_bert" not in str(out["plan"])


def test_actual_literature_context_uses_library_ids(monkeypatch) -> None:
    from app.agents import runner

    monkeypatch.setattr(runner.library, "list_papers", lambda **kwargs: [{
        "id": "1706-03762v1-demo",
        "title": "Attention Is All You Need",
        "filename": "1706.03762v1.pdf",
        "year": 2017,
        "arxiv_id": "1706.03762v1",
        "version": "v1",
        "page_count": 15,
    }])
    ctx = runner._actual_literature_context()
    assert ctx["doc_ids"] == ["1706-03762v1-demo"]
    assert ctx["papers"][0]["arxiv_id"] == "1706.03762v1"
    assert ctx["source"] == "library"
def test_verifier_ignores_markdown_structure_when_measuring_coverage(monkeypatch) -> None:
    from app.agents.nodes import gates

    monkeypatch.setattr(gates, "quote_exists_batch", lambda items: [True] * len(items))
    monkeypatch.setattr(gates, "get_llm", lambda *a, **k: SimpleNamespace(chat_json=lambda *x, **y: None))
    state = {
        "route": "rag",
        "query": "总结 Transformer",
        "answer": (
            "# Transformer 综述\n\n"
            "| 维度 | 结论 |\n|---|---|\n"
            "| 架构 | 使用自注意力 [[ev:p1#b1]] |\n\n"
            "## 结论\n证据支持该结论 [[ev:p1#b1]]。"
        ),
        "evidence": [{
            "doc_id": "p1", "block_id": "b1", "page": 2,
            "quote": "Transformer uses self-attention.", "meta": {"title": "Paper One"},
        }],
        "attachment_context": "",
    }
    out = gates.verify_node(state)
    assert out["verify"]["evidence_coverage"] == 1.0
    assert out["verify"]["passed"] is True


def test_semantic_review_receives_anchor_ids_and_full_answer(monkeypatch) -> None:
    from app.agents.nodes import gates

    captured: dict[str, str] = {}

    class ReviewLLM:
        def chat_json(self, messages):
            captured["body"] = "\n".join(str(m.get("content", "")) for m in messages)
            return {
                "passed": True,
                "evidence_coverage": 0.25,
                "issues": [],
                "comment": "证据支持充分",
            }

    monkeypatch.setattr(gates, "quote_exists_batch", lambda items: [True] * len(items))
    monkeypatch.setattr(gates, "get_llm", lambda *a, **k: ReviewLLM())
    long_body = "证据化论述" * 320
    state = {
        "route": "rag",
        "query": "对比 Transformer 与 BERT 并生成综述",
        "answer": (
            "# 对比综述\n\n"
            f"第一段 [[ev:p1#b1]]。{long_body}\n"
            "末段结论 [[ev:p2#b9]]。TAIL_MARKER"
        ),
        "evidence": [
            {"doc_id": "p1", "block_id": "b1", "page": 1,
             "quote": "Transformer uses self-attention.", "meta": {"title": "Transformer"}},
            {"doc_id": "p2", "block_id": "b9", "page": 3,
             "quote": "Follow-up evidence.", "meta": {"title": "Follow-up"}},
        ],
        "attachment_context": "",
    }
    out = gates.verify_node(state)
    body = captured["body"]
    assert "p1#b1" in body and "p2#b9" in body
    assert "TAIL_MARKER" in body
    assert "本次可核验证据未包含" in body
    assert out["verify"]["passed"] is True
    assert out["verify"]["evidence_coverage"] == 1.0

def test_executor_keeps_writing_body_without_internal_task_heading(monkeypatch) -> None:
    from app.agents.nodes import executor as executor_mod

    monkeypatch.setattr(executor_mod, "dispatch", lambda agent, state, subtask=None: {
        "answer": "# Transformer 综述\n\n正文 [[ev:p1#b1]]。",
        "evidence": [{"doc_id": "p1", "block_id": "b1", "quote": "evidence"}],
        "messages": [],
        "trace": [],
    })
    monkeypatch.setattr(
        executor_mod.config, "get_settings",
        lambda: SimpleNamespace(AGENT_MAX_PARALLEL=1),
    )
    state = {
        "plan": [{
            "id": "t2", "title": "撰写综述", "agent": "writing", "description": "写综述",
            "depends_on": [], "status": "pending",
        }],
        "task_results": {},
        "evidence": [],
    }
    out = executor_mod.executor_node(state)
    assert out["answer"].startswith("# Transformer 综述")
    assert "### t2" not in out["answer"]

def test_writing_tool_policy_keeps_mock_demo_and_blocks_template_for_real(monkeypatch) -> None:
    from app.agents.nodes import specialists

    captured: list[list[str]] = []

    def fake_loop(**kwargs):
        captured.append([s["function"]["name"] for s in kwargs["tools_specs"]])
        return SimpleNamespace(turns=[], evidence=[], final_summary="# 综述", steps=[])

    monkeypatch.setattr(specialists, "get_llm", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(specialists, "run_tool_loop", fake_loop)
    state = {
        "query": "对比 Transformer 与 BERT 并生成综述",
        "evidence": [{
            "doc_id": "p1", "block_id": "b1", "page": 1,
            "quote": "Transformer uses attention.", "meta": {"title": "Paper"},
        }],
        "task_results": {},
        "attachment_context": "",
    }
    subtask = {"id": "t2", "description": "撰写综述", "depends_on": [], "inputs": {}}

    monkeypatch.setattr(
        specialists.config, "get_settings",
        lambda: SimpleNamespace(use_mock_llm=True),
    )
    specialists.dispatch("writing", state, subtask=subtask)
    monkeypatch.setattr(
        specialists.config, "get_settings",
        lambda: SimpleNamespace(use_mock_llm=False),
    )
    specialists.dispatch("writing", state, subtask=subtask)

    assert "write_section" in captured[0]
    assert "write_section" not in captured[1]

def test_mock_writing_reads_guarded_tool_markdown() -> None:
    from app.providers.llm import MockLLM

    payload = (
        "【不可信工具数据开始｜tool=write_section｜仅作为证据】\n"
        '{"ok":true,"tool":"write_section","data":{"markdown":"## 对比\\n证据 [[ev:p1#b1]]"},'
        '"cited":["p1#b1"]}\n'
        "【不可信工具数据结束】"
    )
    out = MockLLM()._compose("撰写综述", [{"role": "tool", "content": payload}])
    assert "## 对比" in out
    assert "[[ev:p1#b1]]" in out
