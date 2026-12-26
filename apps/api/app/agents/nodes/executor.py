"""Executor：按 DAG 拓扑分层执行子任务。

同一层内无依赖的子任务通过线程池真并行；输入状态使用快照隔离，
证据和任务结果在层结束后按确定顺序合并，避免并发写入污染 GraphState。
"""
from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from app import config, runtime
from app.agents.dag import from_dicts, is_finished, ready_subtasks, to_dicts
from app.agents.nodes.specialists import dispatch
from app.schemas import SubTask
from app.schemas.state import GraphState
from app.utils import get_logger, short, timer_ms

log = get_logger("ra.executor")


def _execute_one(subtask: dict[str, Any], task_state: dict[str, Any]) -> tuple[dict[str, Any], int]:
    elapsed = timer_ms()
    update = dispatch(subtask.get("agent", "rag"), task_state, subtask=subtask)
    return update, elapsed()


def _apply_update(t: SubTask, update: dict[str, Any], results: dict[str, Any],
                  evidence_delta: list[dict[str, Any]], messages_delta: list[dict[str, Any]],
                  trace_delta: list[dict[str, Any]], answers: list[str],
                  local_pool: list[dict[str, Any]]) -> None:
    added = list(update.get("evidence") or [])
    local_pool += added
    evidence_delta += added
    messages_delta += list(update.get("messages") or [])
    trace_delta += list(update.get("trace") or [])
    answer = str(update.get("answer") or "")
    t.status = "done"
    # writing 的正文本身已有 Markdown 标题；内部任务编号只用于非正文产物。
    rendered = answer if t.agent == "writing" else f"### {t.id} {t.title}\n{answer}"
    answers.append(rendered)
    results[t.id] = {
        "title": t.title,
        "agent": t.agent,
        "answer": short(answer, 1200),
        "cited": [e.get("doc_id", "") + "#" + e.get("block_id", "") for e in added],
        "latency_ms": 0,
    }


def executor_node(state: GraphState) -> dict[str, Any]:
    plan_raw = list(state.get("plan") or [])
    if not plan_raw:
        return {"trace": [{"node": "executor", "warning": "空计划，跳过"}]}

    tasks: list[SubTask] = from_dicts(plan_raw)
    ready = ready_subtasks(tasks)
    if not ready:
        for t in tasks:
            if t.status == "pending":
                t.status = "failed"
                log.warning("子任务 %s 因依赖未满足被标记 failed", t.id)
        return {
            "plan": to_dicts(tasks),
            "trace": [{"node": "executor", "event": "no_ready_tasks"}],
        }

    settings = config.get_settings()
    max_workers = max(1, min(len(ready), int(getattr(settings, "AGENT_MAX_PARALLEL", 4) or 4)))
    run_key = str(state.get("run_id") or state.get("thread_id") or "")
    rt = runtime.current() or runtime.for_key(run_key)

    def _emit(**kwargs: Any) -> None:
        if rt is not None:
            rt.emit_phase(**kwargs)
    base_state = dict(state)
    prior_results = dict(state.get("task_results") or {})
    prior_evidence = list(state.get("evidence") or [])
    layer_started = timer_ms()

    prepared: list[tuple[SubTask, dict[str, Any], str]] = []
    for t in ready:
        t.status = "running"
        step_id = f"subtask:{t.id}"
        _emit(
            node=f"subtask:{t.id}",
            label=f"子任务 {t.id} · {short(t.title, 42)}",
            summary=f"{t.agent} 开始执行" + (" · 并行" if max_workers > 1 else ""),
            status="running",
            step_id=step_id,
        )
        task_state = dict(base_state)
        task_state["evidence"] = list(prior_evidence)
        task_state["task_results"] = dict(prior_results)
        subtask_payload = t.model_dump(mode="json")
        prepared.append((t, {"subtask": subtask_payload, "state": task_state}, step_id))

    outcomes: dict[str, tuple[dict[str, Any] | None, Exception | None, int]] = {}

    def record_outcome(t: SubTask, step_id: str, update: dict[str, Any] | None,
                       exc: Exception | None, latency_ms: int) -> None:
        outcomes[t.id] = (update, exc, latency_ms)
        if exc is None and update is not None:
            _emit(
                node=f"subtask:{t.id}", label=f"子任务 {t.id} · {short(t.title, 42)}",
                summary=f"{t.agent} 完成 · 证据 {len(update.get('evidence') or [])} 条 · {latency_ms} ms",
                status="done", step_id=step_id,
            )
            return
        _emit(
            node=f"subtask:{t.id}", label=f"子任务 {t.id} · {short(t.title, 42)}",
            summary=f"{t.agent} 失败 · {short(str(exc), 110)} · {latency_ms} ms",
            status="failed", step_id=step_id,
        )

    if max_workers <= 1:
        for t, payload, step_id in prepared:
            elapsed = timer_ms()
            try:
                log.info(">> subtask %s [%s] %s", t.id, t.agent, short(t.title, 40))
                update = dispatch(t.agent, payload["state"], subtask=payload["subtask"])
                latency = elapsed()
                log.info("<< subtask %s done (%dms)", t.id, latency)
                record_outcome(t, step_id, update, None, latency)
            except Exception as exc:  # noqa: BLE001
                latency = elapsed()
                log.error("subtask %s 执行失败：%s: %s", t.id, type(exc).__name__, exc)
                record_outcome(t, step_id, None, exc, latency)
    else:
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ra-dag") as pool:
            future_map = {}
            for t, payload, step_id in prepared:
                ctx = contextvars.copy_context()
                future = pool.submit(
                    ctx.run, _execute_one, payload["subtask"], payload["state"],
                )
                future_map[future] = (t, step_id)
                log.info(">> subtask %s [%s] submitted (%d workers)",
                         t.id, t.agent, max_workers)
            for future in as_completed(future_map):
                t, step_id = future_map[future]
                try:
                    update, latency = future.result()
                    log.info("<< subtask %s done (%dms)", t.id, latency)
                    record_outcome(t, step_id, update, None, latency)
                except Exception as exc:  # noqa: BLE001
                    log.error("subtask %s 执行失败：%s: %s", t.id, type(exc).__name__, exc)
                    record_outcome(t, step_id, None, exc, 0)

    evidence_delta: list[dict[str, Any]] = []
    messages_delta: list[dict[str, Any]] = []
    trace_delta: list[dict[str, Any]] = []
    answers: list[str] = []
    results: dict[str, Any] = dict(prior_results)
    local_pool: list[dict[str, Any]] = list(prior_evidence)

    for t, _payload, _step_id in prepared:
        update, exc, latency_ms = outcomes.get(t.id, (None, RuntimeError("未返回执行结果"), 0))
        if exc is None and update is not None:
            before = len(local_pool)
            _apply_update(t, update, results, evidence_delta, messages_delta,
                          trace_delta, answers, local_pool)
            added = local_pool[before:]
            results[t.id]["cited"] = [e.get("doc_id", "") + "#" + e.get("block_id", "") for e in added]
            results[t.id]["latency_ms"] = latency_ms
        else:
            t.status = "failed"
            t.retry += 1
            results[t.id] = {"error": f"{type(exc).__name__}: {short(str(exc), 200)}",
                             "latency_ms": latency_ms}

    layer_ms = layer_started()
    return {
        "plan": to_dicts(tasks),
        "task_results": results,
        "current_subtask_id": ready[-1].id,
        "answer": "\n\n".join(answers) if answers else state.get("answer", ""),
        "evidence": evidence_delta,
        "messages": messages_delta,
        "trace": trace_delta + [{
            "node": "executor",
            "executed": [t.id for t in ready],
            "parallel": max_workers > 1,
            "max_workers": max_workers,
            "layer_latency_ms": layer_ms,
            "status": {t.id: t.status for t in tasks},
            "progress": f"{sum(1 for t in tasks if t.status in ('done', 'failed', 'skipped'))}/{len(tasks)}",
        }],
    }


def route_after_executor(state: GraphState) -> str:
    tasks = from_dicts(state.get("plan") or [])
    if not tasks or is_finished(tasks):
        return "verifier"
    if not ready_subtasks(tasks):
        log.warning("DAG 无法继续推进，强制进入校验")
        return "verifier"
    return "executor"
