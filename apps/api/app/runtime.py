"""Agent 单轮运行上下文：时间/Token 预算、降级记录与流式进度事件。

ContextVar 让 LangGraph 节点、工具循环与模型 Provider 无需层层透传参数，
也能通过 copy_context() 安全传播到并行子任务线程。
"""
from __future__ import annotations

import contextvars
import threading
import time
from typing import Any, Callable

EventSink = Callable[[dict[str, Any]], None]
_CURRENT: contextvars.ContextVar["RunRuntime | None"] = contextvars.ContextVar(
    "ra_run_runtime", default=None,
)
_REGISTRY: dict[str, "RunRuntime"] = {}
_REGISTRY_LOCK = threading.Lock()


class BudgetExceeded(RuntimeError):
    """本轮时间或 Token 预算已耗尽。"""


class RunRuntime:
    def __init__(self, *, max_seconds: float = 0, max_tokens: int = 0,
                 sink: EventSink | None = None, registry_key: str = "") -> None:
        self.max_seconds = max(0.0, float(max_seconds or 0))
        self.max_tokens = max(0, int(max_tokens or 0))
        self.sink = sink
        self.registry_key = str(registry_key or "")
        self.started_at = time.monotonic()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.degraded: list[dict[str, Any]] = []
        self.guardrails: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self.started_at) * 1000)

    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def check_budget(self) -> None:
        if self.max_seconds and self.elapsed_ms() >= self.max_seconds * 1000:
            raise BudgetExceeded(f"超出单轮时间预算 {int(self.max_seconds)}s")
        if self.max_tokens and self.total_tokens() >= self.max_tokens:
            raise BudgetExceeded(f"超出单轮 Token 预算 {self.max_tokens}")

    def record_usage(self, usage: dict[str, Any] | None) -> None:
        data = usage if isinstance(usage, dict) else {}
        p = int(data.get("prompt_tokens") or 0)
        c = int(data.get("completion_tokens") or 0)
        with self._lock:
            self.prompt_tokens += max(0, p)
            self.completion_tokens += max(0, c)
        self.check_budget()

    def record_degraded(self, kind: str, detail: str, **extra: Any) -> None:
        item = {"kind": kind, "detail": str(detail), **extra}
        with self._lock:
            self.degraded.append(item)
    def record_guardrail(self, stage: str, findings: list[dict[str, Any]],
                         risk: str = "medium", **extra: Any) -> None:
        if not findings:
            return
        item = {
            "stage": str(stage),
            "risk": str(risk or "medium"),
            "count": len(findings),
            "findings": findings[:16],
            **extra,
        }
        with self._lock:
            self.guardrails.append(item)
        self.emit_phase(
            node=f"guardrail:{stage}", label="安全护栏",
            summary=f"已隔离 {len(findings)} 条疑似提示注入内容 · 风险 {risk}",
            status="done", step_id=f"guardrail:{stage}:{len(self.guardrails)}",
        )


    def emit_phase(self, *, node: str, label: str, summary: str,
                   status: str = "done", step_id: str = "", **extra: Any) -> None:
        if self.sink is None:
            return
        payload = {
            "node": node,
            "label": label,
            "summary": summary,
            "status": status,
            "at_ms": self.elapsed_ms(),
        }
        if step_id:
            payload["id"] = step_id
        if extra:
            payload.update(extra)
        try:
            self.sink(payload)
        except Exception:  # noqa: BLE001 —— 观测事件不得影响主业务
            pass

    def usage_summary(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens(),
        }

    def budget_summary(self) -> dict[str, Any]:
        total = self.total_tokens()
        over_time = bool(self.max_seconds and self.elapsed_ms() >= self.max_seconds * 1000)
        over_tokens = bool(self.max_tokens and total >= self.max_tokens)
        return {
            "elapsed_ms": self.elapsed_ms(),
            "max_seconds": self.max_seconds,
            "max_tokens": self.max_tokens,
            "within_budget": not (over_time or over_tokens),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "usage": self.usage_summary(),
            "budget": self.budget_summary(),
            "degraded": list(self.degraded),
            "guardrails": list(self.guardrails),
        }


def register(rt: RunRuntime) -> RunRuntime:
    if rt.registry_key:
        with _REGISTRY_LOCK:
            _REGISTRY[rt.registry_key] = rt
    return rt


def unregister(rt: RunRuntime | None) -> None:
    if rt is not None and rt.registry_key:
        with _REGISTRY_LOCK:
            if _REGISTRY.get(rt.registry_key) is rt:
                _REGISTRY.pop(rt.registry_key, None)


def activate(rt: RunRuntime | None) -> contextvars.Token | None:
    if rt is None:
        return None
    return _CURRENT.set(rt)


def deactivate(token: contextvars.Token | None) -> None:
    if token is not None:
        _CURRENT.reset(token)


def start(*, max_seconds: float = 0, max_tokens: int = 0,
          sink: EventSink | None = None, key: str = "") -> contextvars.Token:
    rt = RunRuntime(max_seconds=max_seconds, max_tokens=max_tokens, sink=sink,
                    registry_key=key)
    register(rt)
    return _CURRENT.set(rt)


def reset(token: contextvars.Token) -> None:
    rt = _CURRENT.get()
    unregister(rt)
    _CURRENT.reset(token)


def current() -> RunRuntime | None:
    return _CURRENT.get()


def for_key(key: str = "") -> RunRuntime | None:
    """供 LangGraph 工作线程 / 并行子任务按 run_id 取回当前运行上下文。"""
    k = str(key or "")
    if not k:
        return _CURRENT.get()
    with _REGISTRY_LOCK:
        return _REGISTRY.get(k)


def emit_phase(**kwargs: Any) -> None:
    rt = current()
    if rt is not None:
        rt.emit_phase(**kwargs)


def record_degraded(kind: str, detail: str, **extra: Any) -> None:
    rt = current()
    if rt is not None:
        rt.record_degraded(kind, detail, **extra)
