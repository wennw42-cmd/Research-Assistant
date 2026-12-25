"""一键科研助手演示脚本。

默认只调用离线可控路径（clarify 分支 / 版本对比 / 图表 / 图谱），不会调用商业 LLM。
需要演示文献有据问答时加 --with-qa。

用法：
    python scripts/demo_walkthrough.py --base-url http://127.0.0.1:8011
    python scripts/demo_walkthrough.py --base-url http://127.0.0.1:8011 --with-qa
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any

import requests


def _get(base: str, path: str, **kw: Any) -> Any:
    r = requests.get(base.rstrip("/") + path, timeout=kw.pop("timeout", 30), **kw)
    r.raise_for_status()
    return r.json()


def _post(base: str, path: str, **kw: Any) -> Any:
    r = requests.post(base.rstrip("/") + path, timeout=kw.pop("timeout", 60), **kw)
    r.raise_for_status()
    return r.json()


def _sse(base: str, path: str, payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    r = requests.post(base.rstrip("/") + path, json=payload, stream=True, timeout=90)
    r.raise_for_status()
    events: list[tuple[str, dict[str, Any]]] = []
    event = "message"
    data_lines: list[str] = []
    for raw in r.iter_lines(decode_unicode=True):
        line = raw or ""
        if not line:
            if data_lines:
                raw_data = "\n".join(data_lines)
                try:
                    data = json.loads(raw_data)
                except json.JSONDecodeError:
                    data = {"raw": raw_data}
                events.append((event, data))
            event, data_lines = "message", []
        elif line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
    return events


def run_demo(base_url: str, *, with_qa: bool = False) -> dict[str, Any]:
    base = base_url.rstrip("/")
    steps: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str, data: Any = None) -> None:
        steps.append({"step": name, "status": "pass" if ok else "fail", "detail": detail, "data": data})
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")

    health = _get(base, "/health")
    status = _get(base, "/api/status")
    record("健康检查与配置", health.get("status") == "ok",
           f"model={status['model']['name']} mock={status['model']['mock']} store={status['retrieval']['vector_store']}")

    papers = _get(base, "/api/papers", params={"status": "ready"}).get("items") or []
    record("文献库", bool(papers), f"ready_papers={len(papers)}")
    if not papers:
        return {"base_url": base, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": steps}

    first = papers[0]
    reader = _get(base, f"/api/papers/{first['id']}/reader")
    blocks = reader.get("blocks") or []
    formulas = [b for b in blocks if b.get("type") == "formula"]
    record("阅读器结构", bool(blocks),
           f"blocks={len(blocks)} formulas={len(formulas)}", {"paper_id": first["id"]})

    # 寻找同主干的 v1/v7 版本对
    pair = None
    for a in papers:
        for b in papers:
            if a["id"] != b["id"] and a.get("base_id") and a.get("base_id") == b.get("base_id"):
                pair = (a, b)
                break
        if pair:
            break
    if pair:
        a, b = pair
        cmp_data = _get(base, f"/api/papers/{a['id']}/compare/{b['id']}")
        repro = (cmp_data.get("reproducibility") or {}).get("comparison") or {}
        record("版本与复现性对比", True,
               f"verdict={cmp_data.get('verdict')} diff={len(cmp_data.get('diff_detail') or [])} repro={repro.get('repo_transition', 'none')}",
               {"a": a["id"], "b": b["id"]})
    else:
        record("版本对比", False, "文献库中没有同主干版本对")

    graph_data = _post(base, "/api/graph", json={"paper_ids": [p["id"] for p in papers[:4]],
                                                "topic": "research"})
    meta = graph_data.get("meta") or {}
    record("引用图谱", bool(meta.get("n_nodes")),
           f"nodes={meta.get('n_nodes')} edges={meta.get('n_edges')} communities={meta.get('n_communities')}")

    csv_text = "model,memory\nDense,16\nSparse,4\n"
    chart = _post(base, "/api/write/chart",
                  files={"file": ("demo.csv", csv_text.encode("utf-8"), "text/csv")},
                  data={"title": "Memory Usage", "figure_no": "1", "format": "tikz"})
    tikz = (chart.get("tikz") or {}).get("script") or ""
    record("CSV → TikZ/pgfplots", "\\documentclass" in tikz,
           f"type={chart.get('chart', {}).get('type')} chars={len(tikz)}")

    if with_qa:
        qa = _post(base, "/api/qa", json={
            "query": "What method or result is reported in the paper?",
            "paper_ids": [first["id"]], "top_k": 4,
        }, timeout=120)
        record("文献有据问答", bool(qa.get("evidence")),
               f"mode={qa.get('mode')} evidence={len(qa.get('evidence') or [])} verified={(qa.get('verification') or {}).get('passed')}")

    thread_id = f"demo-{int(time.time())}"
    started = time.perf_counter()
    events = _sse(base, "/chat/stream", {"query": "你好", "thread_id": thread_id, "user_id": "demo"})
    total_ms = round((time.perf_counter() - started) * 1000, 2)
    result = next((d for e, d in reversed(events) if e == "result"), {})
    phases = sum(1 for e, _ in events if e == "phase")
    tokens = sum(1 for e, _ in events if e == "token")
    record("Agent SSE 流式", result.get("status") == "ok",
           f"phases={phases} tokens={tokens} total_ms={total_ms} usage={bool(result.get('usage'))}")
    try:
        requests.delete(base + f"/thread/{thread_id}", timeout=10)
    except Exception:  # noqa: BLE001
        pass

    return {
        "base_url": base,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "steps": steps,
        "summary": {
            "passed": sum(1 for s in steps if s["status"] == "pass"),
            "failed": sum(1 for s in steps if s["status"] == "fail"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="科研助手一键演示与只读验收")
    ap.add_argument("--base-url", default="http://127.0.0.1:8011")
    ap.add_argument("--with-qa", action="store_true", help="额外执行一次 /api/qa（可能调用已配置模型）")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "demo_walkthrough.json"))
    args = ap.parse_args(argv)

    report = run_demo(args.base_url, with_qa=args.with_qa)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[demo] report: {out}")
    return 0 if report.get("summary", {}).get("failed", 1) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
