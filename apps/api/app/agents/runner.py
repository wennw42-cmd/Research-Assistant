"""Runner：把「记忆 → 图 → 记忆」串起来的唯一对外入口。

上层（FastAPI / CLI / Demo）只认这一组函数，便于以后替换传输协议。
``run_stream`` 额外提供节点级阶段事件与答案分片，供 SSE / WebSocket 适配。
"""
from __future__ import annotations

import queue
import threading
from typing import Any, Iterator, Mapping

from app import config, history, library, runtime
from app.agents.graphs import get_graph
from app.memory import memory
from app.schemas.state import new_state
from app.utils import get_logger, timer_ms

log = get_logger("ra.runner")

_NODE_LABELS = {
    "queued": "接收任务",
    "supervisor": "意图识别与路由",
    "planner": "任务 DAG 规划",
    "specialist": "专业子 Agent 执行",
    "executor": "DAG 子任务执行",
    "verifier": "证据与引用校验",
    "reflector": "反思与重规划",
    "clarify": "澄清 / 快速响应",
    "responder": "组织最终答案",
}


def _thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}


def _build_result(out: Mapping[str, Any], *, thread_id: str, graph_thread: str,
                  turn: int, query: str, status: str,
                  latency_ms: int | None) -> dict[str, Any]:
    settings = config.get_settings()
    return {
        "status": status,
        "thread_id": thread_id,
        "graph_thread": graph_thread,
        "turn": turn,
        "query": query,
        "route": out.get("route"),
        "complexity": out.get("complexity"),
        "confidence": out.get("confidence"),
        "route_reason": out.get("route_reason"),
        "intent": out.get("intent"),
        "plan": out.get("plan") or [],
        "task_results": out.get("task_results") or {},
        "answer": out.get("answer", ""),
        "verify": out.get("verify") or {},
        "evidence": out.get("evidence") or [],
        "trace": out.get("trace") or [],
        "latency_ms": latency_ms,
        "model": settings.LLM_PROVIDER if not settings.use_mock_llm else "mock",
    }


def _partial_answer(out: Mapping[str, Any], reason: str) -> str:
    """预算截断时从已完成子任务构造可读的部分结果。"""
    base = str(out.get("answer") or "").strip()
    parts: list[str] = [base] if base else []
    plan = out.get("plan") or []
    results = out.get("task_results") or {}
    if not parts and isinstance(results, Mapping):
        for task in plan:
            if not isinstance(task, Mapping):
                continue
            result = results.get(task.get("id")) or {}
            text = str(result.get("answer") or "").strip() if isinstance(result, Mapping) else ""
            if text:
                parts.append(f"### {task.get('id', '')} {task.get('title', '')}\n{text}")
    if not parts:
        evidence = out.get("evidence") or []
        parts.append(
            f"本轮在生成最终答案前达到运行预算上限，已完成部分检索与工具步骤；"
            f"当前保留 {len(evidence)} 条证据，详见下文引用来源。"
        )
    parts.append(
        f"> [警告] {reason}，系统已提前收口；可拆分任务、减少文献范围或提高 AGENT_MAX_TOKENS 后重试。"
    )
    return "\n\n".join(parts)


def _recover_partial(out: dict[str, Any], exc: Exception) -> dict[str, Any]:
    """把预算异常恢复成带证据和告警的 partial 结果，而不是让整轮失败。"""
    out = dict(out)
    verify = dict(out.get("verify") or {})
    issues = list(verify.get("issues") or [])
    message = f"运行被截断：{exc}"
    if not any("预算" in str(item) or "截断" in str(item) for item in issues):
        issues.append(message)
    verify.update({
        "passed": False,
        "issues": issues[:6],
        "evidence_coverage": verify.get("evidence_coverage", 0.0),
        "citation_valid": bool(verify.get("citation_valid")),
        "quote_faithful": bool(verify.get("quote_faithful")),
        "fixed": list(verify.get("fixed") or []),
    })
    out["verify"] = verify
    out["answer"] = _partial_answer(out, str(exc))
    try:
        from app.agents.nodes.gates import responder_node

        responded = responder_node(out)
        if responded.get("answer"):
            out["answer"] = responded["answer"]
        if responded.get("trace"):
            out["trace"] = list(out.get("trace") or []) + list(responded["trace"])
    except Exception:  # noqa: BLE001 —— 恢复路径不能再因格式化失败
        pass
    return out


def _persist_run(result: Mapping[str, Any]) -> None:
    """Agent 执行落库；失败只告警，不影响回答。"""
    try:
        history.save_agent_run(result)
    except Exception as exc:  # noqa: BLE001
        log.warning("agent run 落库失败（%s）：%s: %s",
                    result.get("graph_thread"), type(exc).__name__, exc)


def _turn_of(graph_thread: str) -> int:
    tail = graph_thread.rsplit("#t", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _actual_literature_context() -> dict[str, Any]:
    """从真实文献库生成 Agent 可见的文献清单，杜绝 Planner 编造 doc_id。"""
    try:
        rows = library.list_papers(status="ready", limit=100)
    except Exception as exc:  # noqa: BLE001
        log.warning("读取真实文献库上下文失败：%s", exc)
        rows = []
    papers = [{
        "doc_id": row["id"],
        "title": row.get("title") or row.get("filename") or row["id"],
        "year": row.get("year"),
        "arxiv_id": row.get("arxiv_id") or "",
        "version": row.get("version") or "",
        "pages": row.get("page_count") or 0,
    } for row in rows]
    return {
        "doc_ids": [p["doc_id"] for p in papers],
        "doc_count": len(papers),
        "titles": {p["doc_id"]: p["title"] for p in papers},
        "papers": papers,
        "glossary_size": 0,
        "source": "library",
    }


def _prepare(query: str, thread_id: str, user_id: str, attachment: str):
    """装配本轮状态、历史记忆与图线程。run / run_stream 共用，避免行为漂移。"""
    graph = get_graph()
    attachment = str(attachment or "")[:20_000]

    memory.append(thread_id, "user", query)
    state = new_state(query, thread_id=thread_id, user_id=user_id,
                      attachment_context=attachment)
    actual_literature = _actual_literature_context()
    if actual_literature["doc_count"] or not config.get_settings().use_mock_llm:
        state["literature"] = actual_literature
    else:
        # mock/demo 无真实文献时保留内置演示上下文；真实模式绝不注入虚构 doc_id。
        state["literature"] = memory.build_literature_context(user_id)

    # 注入历史：最近若干轮原文 + 更早的滚动摘要
    history_messages = memory.get_history(thread_id, limit=8)
    summary = memory.get_summary(thread_id)
    if history_messages:
        state["messages"] = (
            [{"role": m["role"], "content": m["content"]} for m in history_messages[:-1]]
            + state["messages"]
        )
    if summary:
        state["literature"]["conversation_summary"] = summary

    # 每个新问题开一个新的图线程：checkpointer 会累积带 reducer 的字段，
    # 复用同一 thread 会让上一轮的 evidence/trace 混入本轮，污染证据与校验。
    turn = memory.next_turn(thread_id)
    graph_thread = f"{thread_id}#t{turn}"
    state.pop("evidence", None)   # 证据池按轮次重建，不跨轮继承
    return graph, graph_thread, turn, state, timer_ms()


def _finalize(out: Mapping[str, Any], *, thread_id: str, graph_thread: str,
              turn: int, query: str, elapsed, interrupted: bool,
              partial: bool = False) -> dict[str, Any]:
    """落库、更新任务态与对话记忆，返回统一结果对象。"""
    result = _build_result(
        out,
        thread_id=thread_id,
        graph_thread=graph_thread,
        turn=turn,
        query=query,
        status="awaiting_human" if interrupted else ("partial" if partial else "ok"),
        latency_ms=elapsed(),
    )
    rt = runtime.current() or runtime.for_key(graph_thread)
    snapshot = rt.snapshot() if rt is not None else {}
    if snapshot:
        result.update(snapshot)
    # 先落库（等待态也要留档），再做进程内记忆；/task 在人工确认期间能看到 DAG。
    _persist_run(result)
    memory.save_task_state(thread_id, result["plan"], result["task_results"])

    if interrupted:
        log.info("graph_thread=%s 等待人工确认（HITL）", graph_thread)
        return {
            "status": "awaiting_human",
            "thread_id": thread_id,
            "graph_thread": graph_thread,
            "interrupt": str(out.get("__interrupt__", ""))[:300],
            **snapshot,
        }

    memory.append(thread_id, "assistant", result["answer"])
    log.info("完成 route=%s plan=%d evidence=%d latency=%dms",
             result["route"], len(result["plan"]), len(result["evidence"]), result["latency_ms"])
    return result


def run(query: str, thread_id: str = "default", user_id: str = "anonymous",
        attachment: str = "") -> dict[str, Any]:
    """执行一轮对话。返回结构化结果，供 API 直接序列化。"""
    settings = config.get_settings()
    graph, graph_thread, turn, state, elapsed = _prepare(
        query, thread_id, user_id, attachment,
    )
    state["run_id"] = graph_thread
    runtime_token = runtime.start(
        max_seconds=settings.AGENT_MAX_WALL_SECONDS,
        max_tokens=settings.AGENT_MAX_TOKENS,
        key=graph_thread,
    )
    try:
        partial = False
        try:
            out = graph.invoke(state, config=_thread_config(graph_thread))
        except runtime.BudgetExceeded as exc:
            log.warning("Agent 预算截断，构造 partial 结果：%s", exc)
            snapshot = graph.get_state(_thread_config(graph_thread))
            out = _recover_partial(dict(getattr(snapshot, "values", {}) or {}), exc)
            partial = True
        return _finalize(
            out,
            thread_id=thread_id,
            graph_thread=graph_thread,
            turn=turn,
            query=query,
            elapsed=elapsed,
            interrupted="__interrupt__" in out,
            partial=partial,
        )
    finally:
        runtime.reset(runtime_token)


def _phase_summary(node: str, update: Mapping[str, Any]) -> str:
    """把节点增量压缩成一条人类可读的执行说明（不暴露隐藏思维链）。"""
    if node == "supervisor":
        route = update.get("route") or "unknown"
        conf = update.get("confidence")
        conf_text = f" · 置信度 {float(conf):.0%}" if isinstance(conf, (int, float)) else ""
        return f"路由到 {route}{conf_text}"
    if node == "planner":
        plan = update.get("plan") or []
        return f"生成 {len(plan)} 个子任务的 DAG"
    if node == "executor":
        trace = update.get("trace") or []
        last = next((t for t in reversed(trace) if isinstance(t, dict)), {})
        progress = last.get("progress", "")
        executed = last.get("executed") or []
        ids = "、".join(executed) if executed else "无"
        parallel = " · 并行" if last.get("parallel") else ""
        layer_ms = last.get("layer_latency_ms")
        timing = f" · {layer_ms} ms" if layer_ms is not None else ""
        return f"推进任务 {ids}{parallel}" + (f" · 总进度 {progress}" if progress else "") + timing
    if node == "specialist":
        evidence = update.get("evidence") or []
        return f"专业 Agent 返回结果 · 证据 {len(evidence)} 条"
    if node == "verifier":
        verify = update.get("verify") if isinstance(update.get("verify"), Mapping) else update
        passed = bool(verify.get("passed"))
        coverage = verify.get("evidence_coverage")
        cover_text = f" · 证据覆盖 {float(coverage):.0%}" if isinstance(coverage, (int, float)) else ""
        issues = verify.get("issues") or []
        return ("校验通过" if passed else f"发现 {len(issues)} 个待修正问题") + cover_text
    if node == "reflector":
        revision = update.get("revision", "?")
        return f"第 {revision} 轮反思与重规划"
    if node == "clarify":
        return "命中澄清 / 快速响应分支"
    if node == "responder":
        return "答案、证据与引用来源已整理完成"
    return "节点执行完成"


def _token_chunks(text: str, size: int = 4) -> Iterator[str]:
    """把最终答案切为小片段，供前端逐片渲染；不改变原始内容。"""
    for start in range(0, len(text), size):
        yield text[start:start + size]


def run_stream(query: str, thread_id: str = "default", user_id: str = "anonymous",
               attachment: str = "") -> Iterator[tuple[str, dict[str, Any]]]:
    """流式执行一轮对话。

    事件协议：``phase``（节点/子任务/工具进度）→ ``token``（答案分片）→ ``result``。
    ContextVar 运行上下文把工具与并行子任务产生的事件实时回传到 SSE 队列。
    """
    settings = config.get_settings()
    graph, graph_thread, turn, state, elapsed = _prepare(
        query, thread_id, user_id, attachment,
    )
    state["run_id"] = graph_thread
    events: queue.Queue[tuple[str, Any]] = queue.Queue()
    rt = runtime.register(runtime.RunRuntime(
        max_seconds=settings.AGENT_MAX_WALL_SECONDS,
        max_tokens=settings.AGENT_MAX_TOKENS,
        sink=lambda event: events.put(("progress", event)),
        registry_key=graph_thread,
    ))
    try:
        config_ = _thread_config(graph_thread)
        yield ("phase", {
            "node": "queued",
            "label": _NODE_LABELS["queued"],
            "summary": "Agent 工作流已启动",
            "status": "done",
            "at_ms": elapsed(),
        })

        def producer() -> None:
            context_token = runtime.activate(rt)
            try:
                for chunk in graph.stream(state, config=config_, stream_mode="updates"):
                    events.put(("chunk", chunk))
            except Exception as exc:  # noqa: BLE001
                events.put(("error", exc))
            finally:
                runtime.deactivate(context_token)
                events.put(("done", None))

        worker = threading.Thread(
            target=producer, daemon=True, name="ra-graph-stream",
        )
        worker.start()

        interrupted = False
        stream_error: Exception | None = None
        while True:
            kind, payload = events.get()
            if kind == "done":
                break
            if kind == "error":
                stream_error = payload if isinstance(payload, Exception) else RuntimeError(str(payload))
                break
            if kind == "progress":
                yield ("phase", payload)
                continue
            chunk = payload
            if not isinstance(chunk, Mapping):
                continue
            if "__interrupt__" in chunk:
                interrupted = True
                continue
            for node, raw_update in chunk.items():
                update = raw_update if isinstance(raw_update, Mapping) else {}
                yield ("phase", {
                    "node": str(node),
                    "label": _NODE_LABELS.get(str(node), str(node)),
                    "summary": _phase_summary(str(node), update),
                    "status": "done",
                    "at_ms": elapsed(),
                })
        worker.join(timeout=1.0)
        if stream_error is not None and not isinstance(stream_error, runtime.BudgetExceeded):
            raise stream_error

        snapshot = graph.get_state(config_)
        out = dict(getattr(snapshot, "values", {}) or {})
        if stream_error is not None:
            out = _recover_partial(out, stream_error)
        if interrupted:
            out["__interrupt__"] = out.get("__interrupt__", "等待人工确认")
        partial = stream_error is not None or not rt.budget_summary().get("within_budget", True)
        result = _finalize(
            out,
            thread_id=thread_id,
            graph_thread=graph_thread,
            turn=turn,
            query=query,
            elapsed=elapsed,
            interrupted=interrupted,
            partial=partial,
        )
        if result.get("status") == "awaiting_human":
            yield ("result", result)
            return

        answer = str(result.get("answer") or "")
        for piece in _token_chunks(answer):
            yield ("token", {"text": piece})
        yield ("result", result)
    finally:
        runtime.unregister(rt)


def resume(graph_thread: str, decision: str = "approved", feedback: str = "") -> dict[str, Any]:
    """HITL 恢复执行。graph_thread 为 run() 返回的图线程 ID；decision ∈ approved | rejected。"""
    from langgraph.types import Command

    settings = config.get_settings()
    runtime_token = runtime.start(
        max_seconds=settings.AGENT_MAX_WALL_SECONDS,
        max_tokens=settings.AGENT_MAX_TOKENS,
        key=graph_thread,
    )
    try:
        graph = get_graph()
        out = graph.invoke(
            Command(resume={"decision": decision, "feedback": feedback}),
            config=_thread_config(graph_thread),
        )
        thread_id = graph_thread.split("#t", 1)[0]
        result = _build_result(
            out, thread_id=thread_id, graph_thread=graph_thread,
            turn=_turn_of(graph_thread), query=str(out.get("query") or ""),
            status="ok", latency_ms=None,
        )
        rt = runtime.current()
        if rt is not None:
            result.update(rt.snapshot())
        _persist_run(result)  # 同 graph_thread 原地更新等待中的那条记录
        memory.append(thread_id, "assistant", result["answer"])
        memory.save_task_state(thread_id, result["plan"], result["task_results"])
        return result
    finally:
        runtime.reset(runtime_token)


def get_task_state(thread_id: str) -> dict[str, Any]:
    return memory.load_task_state(thread_id)


def reset(thread_id: str) -> None:
    memory.clear(thread_id)
