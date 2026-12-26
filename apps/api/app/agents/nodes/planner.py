r"""Planner：把复合意图拆成可执行 DAG。

输入示例：「对比 Transformer 与 BERT 并生成综述」
输出示例（依赖而非链）：
        t1 检索             ← 根
       /  \
    t2 对比  t3 图谱        ← 可并行
       \  /
        t4 撰写综述
             |
        t5 导出 LaTeX

设计要点：
1. **模型产出 + 硬校验**：LLM 只负责"想"，结果的合法性由 validate_and_repair 兜底；
2. **可 replan**：反思节点把 critique 注入后重跑本节点，产出修订后的 DAG；
3. **粒度约束**：子任务 3~7 个，太少退化成单步、太多会拖垮延迟与预算。
"""
from __future__ import annotations

import re
from typing import Any

from app import guardrails, runtime
from app.agents.dag import KNOWN_AGENTS, to_dicts, validate_and_repair
from app.agents.tools.builtin import AGENT_SCOPES
from app.agents.tools.registry import registry
from app.schemas.state import GraphState
from app.utils import get_logger, short

log = get_logger("ra.planner")

AGENT_DESC = {
    "parse": "负责文档解析、OCR、语义去重与版本链判定",
    "retrieval": "负责文献检索、外部元数据获取、追踪与推荐",
    "rag": "负责基于检索证据的多文问答、对比与推理",
    "translation": "负责版式感知翻译与双语锚点维护",
    "graph": "负责引用关系挖掘、社区发现与主路径分析",
    "writing": "负责章节撰写、图表生成与 LaTeX/BibTeX 导出",
}


def _tool_menu() -> str:
    lines = []
    for agent in sorted(KNOWN_AGENTS):
        names = [t.name for t in registry._tools.values() if set(t.scopes) & set(AGENT_SCOPES.get(agent, ()))]
        lines.append(f"- {agent}（{AGENT_DESC[agent]}）：可用工具 {names}")
    return "\n".join(lines)


AGENT_MENU = "Agent 与工具：\n" + _tool_menu()


PLANNER_SYSTEM = """你是科研助手的任务规划器。把用户的复合科研指令拆解为 3~5 个完成目标所必需的最小子任务 DAG。

硬性约束：
1. 每个子任务的 agent 必须来自：{agents}
2. depends_on 只能引用已定义的 id；能并行的必须并行（不要拉成一条链）
3. 每个子任务要写清 inputs，下游需要的字段必须能在上游产出里找到
4. 术语/引用类交付物必须由带证据的工具产出，禁止凭空撰写
5. 只能使用“真实文献库”列出的 doc_id；不得编造 doc_id，不得把库外或未解析论文当成已解析文献
6. 已有解析文献不需要安排 parse 子任务；只有用户明确要求版本去重、重新解析或扫描件 OCR 时才安排 parse。若目标论文不在库中，最多安排一个 retrieval 子任务，并优先只做一次 fetch_paper(source="openalex") 获取元数据，避免同一论文在多个外部源重复抓取
7. 用户未要求翻译或引用图谱时，不要额外添加 translation / graph 子任务；库内检索与对比尽量合并到一个 rag 子任务，优先 3~4 个必要子任务
8. 用户要求综述时，至少有一个 writing 子任务依赖对比/证据结果；LaTeX/BibTeX 导出尽量合并到同一 writing 子任务

输出严格 JSON（不要代码块、不要解释）：
{{"goal":"...","rationale":"...","subtasks":[{{"id":"t1","title":"...","agent":"rag","description":"...",
  "inputs":{{}},"depends_on":[],"tool_hints":["hybrid_search"]}}]}}
"""


def _library_brief(context: dict[str, Any]) -> str:
    papers = context.get("papers") if isinstance(context, dict) else None
    if isinstance(papers, list) and papers:
        lines = []
        for paper in papers[:40]:
            if not isinstance(paper, dict):
                continue
            bits = [str(paper.get("year") or "年份未知")]
            if paper.get("arxiv_id"):
                bits.append(str(paper["arxiv_id"]))
            if paper.get("version"):
                bits.append(str(paper["version"]))
            lines.append(
                f"- doc_id={paper.get('doc_id') or ''} | {short(str(paper.get('title') or ''), 120)} | {' · '.join(bits)}"
            )
        if lines:
            return "\n".join(lines)
    return short(str(context), 800)


def _library_aware_plan(query: str) -> dict[str, Any]:
    """LLM 规划不可用时的低风险模板：基于真实库检索证据，再写成稿。"""
    return {
        "goal": short(query, 80),
        "rationale": "优先复用真实文献库证据；目标缺失时检索外部元数据，避免重复解析和虚构 doc_id。",
        "subtasks": [
            {
                "id": "t1",
                "title": "检索库内证据并完成对比分析",
                "agent": "rag",
                "description": (
                    "先基于真实文献库检索与目标相关的原文证据并对比；若目标论文不在库中，"
                    "使用 fetch_paper 获取外部元数据并明确标注库外来源，不得编造 doc_id。"
                ),
                "inputs": {"query": query},
                "depends_on": [],
                "tool_hints": ["hybrid_search", "fetch_paper", "compare_claims"],
            },
            {
                "id": "t2",
                "title": "撰写带引用的对比综述",
                "agent": "writing",
                "description": (
                    "基于 t1 的对比结果与证据池撰写综述，所有引用必须来自证据池；"
                    "按需导出 LaTeX/BibTeX，不新增未见参考文献。"
                ),
                "inputs": {"comparison": "t1.comparison", "evidence_blocks": "t1.evidence"},
                "depends_on": ["t1"],
                "tool_hints": ["write_section", "export_latex"],
            },
        ],
    }


def _is_lean_compare_survey(query: str) -> bool:
    text = str(query or "")
    has_compare = bool(re.search(r"对比|比较|区别|差异|versus|vs\.?", text, re.I))
    has_survey = bool(re.search(r"综述|survey|撰写|写成|生成.{0,12}(?:综述|总结)|总结", text, re.I))
    extra = bool(re.search(r"图谱|引用网络|主路径|翻译|双语|去重|版本对比|重新解析|扫描件|ocr|parse", text, re.I))
    return has_compare and has_survey and not extra


def planner_node(state: GraphState) -> dict[str, Any]:
    query = state.get("query", "")
    critique = (state.get("verify") or {}).get("issues") or []
    library_context = state.get("literature") or {}
    library_brief = _library_brief(library_context)
    attached = (state.get("attachment_context") or "").strip()
    attach_note = ""
    if attached:
        run_key = str(state.get("run_id") or state.get("thread_id") or "")
        safe_attach = guardrails.wrap_untrusted(
            attached[:6000], source="用户附件（规划阶段）", runtime_key=run_key,
        )
        attach_note = f"\n{safe_attach}\n"

    from app.providers.llm import get_llm

    llm = get_llm(runtime_key=str(state.get("run_id") or state.get("thread_id") or ""))
    replan_note = ""
    if critique:
        replan_note = (
            "\n\n【上一轮执行存在问题，请在本次规划中修正】\n"
            + "\n".join(f"- {c}" for c in critique[:6])
            + "\n请据此调整子任务分解、工具选择或依赖顺序。"
        )

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM.format(agents=", ".join(sorted(KNOWN_AGENTS)))},
        {"role": "user", "content": (
            f"用户目标：{query}\n"
            f"真实文献库（只能把这些 doc_id 当作已解析文献；列表为空时不得假设库内有论文）：\n"
            f"{library_brief}\n"
            f"{attach_note}"
            f"可用 {AGENT_MENU}\n"
            f"请规划 DAG。{replan_note}"
        )},
    ]
    source = "llm"
    try:
        raw = llm.chat_json(messages)
        plan = validate_and_repair(raw, goal=query) if raw else None
    except runtime.BudgetExceeded:
        # 预算耗尽后不再发起额外 LLM 调用：优先保留现有计划，否则使用离线模板。
        source = "budget_fallback"
        current = state.get("plan") or []
        log.warning("规划阶段预算已耗尽，保留现有计划=%d 个子任务", len(current))
        plan = validate_and_repair(
            {"goal": query, "rationale": "预算耗尽，保留现有计划", "subtasks": current},
            goal=query,
        ) if current else None

    if plan is None or not plan.subtasks:
        log.warning("LLM 规划不可用，回落启发式模板")
        if isinstance(library_context, dict) and library_context.get("doc_ids"):
            plan = validate_and_repair(_library_aware_plan(query), goal=query)
            if source == "llm":
                source = "library_fallback"
        else:
            from app.providers.llm import _mock_plan

            plan = validate_and_repair(_mock_plan(query), goal=query)
            if source == "llm":
                source = "heuristic"

    # 常见「对比 + 综述」任务若被模型拆得过细（多个 retrieval/rag），收敛为证据对比 + 成稿两步，
    # 既保留真实证据链，又避免重复检索拖垮时间/Token 预算。
    if (
        isinstance(library_context, dict)
        and library_context.get("doc_ids")
        and plan is not None
        and plan.subtasks
        and _is_lean_compare_survey(query)
    ):
        agents = [subtask.agent for subtask in plan.subtasks]
        if len(agents) > 3 or sum(1 for a in agents if a in ("rag", "retrieval")) >= 2:
            lean = validate_and_repair(_library_aware_plan(query), goal=query)
            if lean and lean.subtasks:
                plan = lean
                source = "lean_compare_survey"

    plan_dicts = to_dicts(plan.subtasks)
    log.info("生成计划 source=%s 子任务=%s", source, [(t["id"], t["agent"], t["depends_on"]) for t in plan_dicts])
    return {
        "plan": plan_dicts,
        "current_subtask_id": "",
        "complexity": "composite",
        "intent": plan.goal,
        "route_reason": f"{state.get('route_reason', '')} | plan({source}): {short(plan.rationale, 80)}",
        "trace": [{"node": "planner", "source": source, "n_subtasks": len(plan_dicts),
                   "edges": [[t["id"], d] for t in plan_dicts for d in t["depends_on"]]}],
    }

