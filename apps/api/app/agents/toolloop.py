"""Function Calling 执行循环（所有专业子 Agent 共用的"手"）。

一次 run_tool_loop = 单条 ReAct 微循环：
    LLM(带 tools) → tool_calls → 逐个执行（统一信封）→ 结果回灌 → 再问 LLM
直到：① 模型不再调用工具；② 达到步数上限（防止预算失控）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from app import config, guardrails, runtime
from app.agents.tools.registry import RunContext, registry
from app.providers.llm import BaseLLM
from app.utils import get_logger, short

log = get_logger("ra.loop")


@dataclass
class LoopResult:
    assistant_text: str = ""
    turns: list[dict[str, Any]] = field(default_factory=list)   # 本轮新增的全部消息
    evidence: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    final_summary: str = ""


def _dedup_evidence(pool: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = {e.get("doc_id", "") + "#" + e.get("block_id", "") for e in pool}
    out = list(pool)
    for e in new:
        key = e.get("doc_id", "") + "#" + e.get("block_id", "")
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


_MAX_TOOL_MESSAGE_CHARS = 12_000


def _compact_value(value: Any, *, depth: int = 0, max_str: int = 600, max_list: int = 10) -> Any:
    if depth > 5:
        return short(str(value), max_str)
    if isinstance(value, str):
        return short(value, max_str)
    if isinstance(value, Mapping):
        return {
            str(k): _compact_value(v, depth=depth + 1, max_str=max_str, max_list=max_list)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _compact_value(v, depth=depth + 1, max_str=max_str, max_list=max_list)
            for v in list(value)[:max_list]
        ]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return short(str(value), max_str)


def _compact_tool_result(env: Mapping[str, Any], tool_name: str) -> dict[str, Any]:
    """构造回灌给 LLM 的紧凑工具结果；完整证据仍保存在 env['cited']。"""
    out: dict[str, Any] = {"ok": bool(env.get("ok")), "tool": str(env.get("tool") or tool_name)}
    for key in ("error", "hint"):
        if env.get(key):
            out[key] = short(str(env.get(key)), 500)
    data = env.get("data")
    data = data if isinstance(data, Mapping) else {}
    cited = env.get("cited") if isinstance(env.get("cited"), list) else []

    if tool_name == "hybrid_search":
        hits: list[dict[str, Any]] = []
        for hit in data.get("hits") or []:
            if not isinstance(hit, Mapping):
                continue
            meta = hit.get("meta") if isinstance(hit.get("meta"), Mapping) else {}
            hits.append({
                "doc_id": hit.get("doc_id"),
                "block_id": hit.get("block_id"),
                "page": hit.get("page"),
                "score": hit.get("score"),
                "title": short(str(meta.get("title") or ""), 120),
                "quote": short(str(hit.get("quote") or ""), 500),
            })
        out["data"] = {
            "query": data.get("query"),
            "mode": data.get("mode"),
            "warnings": _compact_value(data.get("warnings") or [], max_list=8),
            "hits": hits[:8],
        }
        out["cited"] = [
            f"{item.get('doc_id')}#{item.get('block_id')}"
            for item in hits if item.get("doc_id") and item.get("block_id")
        ]
        diagnostics = data.get("diagnostics")
        if isinstance(diagnostics, Mapping):
            out["diagnostics"] = _compact_value({
                "stages": diagnostics.get("stages") or {},
                "filter_relaxed": diagnostics.get("filter_relaxed"),
                "options": diagnostics.get("options") or {},
            })
    elif tool_name == "fetch_paper":
        papers: list[dict[str, Any]] = []
        for paper in data.get("papers") or []:
            if not isinstance(paper, Mapping):
                continue
            papers.append({
                key: short(str(paper.get(key) or ""), 350)
                for key in ("arxiv_id", "title", "published", "url", "abstract")
                if paper.get(key)
            })
        out["data"] = {
            "source": data.get("source"),
            "mode": data.get("mode"),
            "warnings": _compact_value(data.get("warnings") or [], max_list=8),
            "papers": papers[:5],
        }
    else:
        out["data"] = _compact_value(data)
        if cited:
            out["cited"] = [
                f"{item.get('doc_id')}#{item.get('block_id')}"
                for item in cited[:12]
                if isinstance(item, Mapping) and item.get("doc_id") and item.get("block_id")
            ]

    metrics = env.get("metrics")
    if metrics:
        out["metrics"] = _compact_value(metrics, max_str=160, max_list=10)
    return out


def run_tool_loop(
    llm: BaseLLM,
    messages: Sequence[dict[str, Any]],
    tools_specs: Sequence[dict[str, Any]],
    ctx: RunContext,
    evidence_pool: list[dict[str, Any]] | None = None,
    max_steps: int | None = None,
) -> LoopResult:
    """执行带工具的多步推理，返回本轮新增消息、累计证据与执行步骤。"""
    settings = config.get_settings()
    max_steps = max_steps or settings.AGENT_MAX_TOOL_STEPS
    result = LoopResult()
    msgs: list[dict[str, Any]] = list(messages)
    pool: list[dict[str, Any]] = list(evidence_pool or [])

    stop_reason = ""
    rt = runtime.current() or runtime.for_key(ctx.trace_id)
    for step in range(1, max_steps + 1):
        try:
            if rt is not None:
                rt.check_budget()
            resp = llm.chat(msgs, tools=tools_specs)
        except runtime.BudgetExceeded as exc:
            stop_reason = str(exc)
            log.warning("tool loop 被预算截断: %s", exc)
            break
        except Exception as exc:  # noqa: BLE001
            stop_reason = f"模型调用失败：{type(exc).__name__}: {short(str(exc), 160)}"
            log.error("tool loop 模型调用失败: %s", exc)
            break
        if not resp.has_calls:
            result.final_summary = resp.content
            if resp.content:
                result.turns.append({"role": "assistant", "content": resp.content})
            break

        msgs.append({"role": "assistant", "content": resp.content or "", "tool_calls": resp.tool_calls})
        result.turns.append({"role": "assistant", "content": resp.content or "", "tool_calls": resp.tool_calls})

        for call_idx, call in enumerate(resp.tool_calls, 1):
            name = call["function"]["name"]
            args_raw = call["function"].get("arguments", "{}")
            tool_id = f"tool:{step}:{call_idx}:{name}"
            if rt is not None:
                rt.emit_phase(
                    node=f"tool:{name}", label=f"调用工具 · {name}",
                    summary=short(str(args_raw).replace("\n", " "), 100),
                    status="running", step_id=tool_id,
                )
                try:
                    rt.check_budget()
                except runtime.BudgetExceeded as exc:
                    rt.emit_phase(
                        node=f"tool:{name}", label=f"工具 · {name}",
                        summary=f"因预算限制未执行：{exc}", status="failed", step_id=tool_id,
                    )
                    stop_reason = str(exc)
                    break
            ctx.extra["evidence_pool"] = pool           # 让 write_section 等工具吃到已有证据
            env = registry.invoke(name, args_raw, ctx)
            # 全量结果只用于本地证据池和 Guardrail 审计；回灌 LLM 前做紧凑化，避免上下文膨胀。
            _, guard_findings = guardrails.sanitize_tool_result(
                env, tool_name=name, runtime_key=ctx.trace_id,
            )
            compact_env = _compact_tool_result(env, name)
            safe_tool_payload, _ = guardrails.sanitize_tool_result(
                compact_env, tool_name=name, runtime_key=ctx.trace_id, record=False,
            )
            if len(safe_tool_payload) > _MAX_TOOL_MESSAGE_CHARS:
                safe_tool_payload = (
                    safe_tool_payload[:_MAX_TOOL_MESSAGE_CHARS]
                    + "\n【工具输出过长，已截断；完整证据保存在证据池】"
                )
            tool_msg = {
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "name": name,
                "content": safe_tool_payload,
            }
            msgs.append(tool_msg)
            result.turns.append(tool_msg)
            new_cards = env.get("cited") or []
            pool = _dedup_evidence(pool, new_cards)
            result.steps.append({
                "step": step, "tool": name, "ok": env.get("ok"),
                "args": args_raw if len(args_raw) < 300 else args_raw[:300] + "…",
                "cited": len(new_cards),
                "mode": (env.get("data") or {}).get("mode", ""),
                "guardrail_findings": len(guard_findings),
                "metrics": env.get("metrics") or {},
                "latency_ms": (env.get("metrics") or {}).get("latency_ms"),
            })
            latency_ms = (env.get("metrics") or {}).get("latency_ms")
            if rt is not None:
                ok = bool(env.get("ok"))
                rt.emit_phase(
                    node=f"tool:{name}", label=f"工具 · {name}",
                    summary=(f"完成 · 证据 {len(new_cards)} 条" if ok else "失败 · 请查看工具返回")
                            + (f" · 隔离 {len(guard_findings)} 条注入" if guard_findings else "")
                            + (f" · {latency_ms} ms" if latency_ms is not None else ""),
                    status="done" if ok else "failed", step_id=tool_id,
                )
            log.info("step=%d tool=%-20s ok=%s cited=%d", step, name, env.get("ok"), len(new_cards))
        if stop_reason:
            break

    if stop_reason and not result.final_summary:
        result.final_summary = f"（运行预算或模型异常，已提前收口）{stop_reason}"

    # 收口：若最后一步是工具结果（模型还没说话），强制要一次无工具的总结
    if not result.final_summary:
        try:
            if rt is not None:
                rt.check_budget()
            closing = llm.chat(
                msgs + [{"role": "user", "content": "基于上述工具结果给出结构化结论，保留引用锚点。"}],
                tools=None,
            )
            result.final_summary = closing.content
            result.turns.append({"role": "assistant", "content": closing.content})
        except runtime.BudgetExceeded as exc:
            result.final_summary = f"（运行预算限制，提前收口）{exc}"
        except Exception as exc:  # noqa: BLE001
            result.final_summary = f"（模型暂时不可用，已收口）{short(str(exc), 160)}"

    result.evidence = pool
    result.assistant_text = short(result.final_summary, 4000)
    return result
