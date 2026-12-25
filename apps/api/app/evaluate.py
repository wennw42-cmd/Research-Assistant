"""离线量化评测与性能基线。

运行：
    python -m app.evaluate
    python -m app.evaluate --quick          # 跳过 541 页长文档与 OCR
    python -m app.evaluate --out docs/EVALUATION.md --json-out docs/evaluation_report.json

报告只输出本次真实运行得到的数字；OCR 依赖缺失时明确标记 skipped，不伪造结果。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime
from pathlib import Path
from typing import Any

from app.utils import get_logger

log = get_logger("ra.evaluate")
APP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = APP_DIR.parent.parent


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _benchmark_chart_tikz() -> dict[str, Any]:
    from app.chart import analyze, demo_input

    src = demo_input()
    started = time.perf_counter()
    out = analyze(src["rows"], src["schema"], title="Evaluation Chart", figure_no=1)
    elapsed = _elapsed_ms(started)
    script = str((out.get("tikz") or {}).get("script") or "")
    return {
        "status": "pass" if "\\documentclass" in script and "\\addplot" in script else "fail",
        "elapsed_ms": elapsed,
        "chart_type": out["chart"]["type"],
        "tikz_chars": len(script),
    }


def _benchmark_hybrid_rag() -> dict[str, Any]:
    from app.retrieval.bm25 import BM25Index
    from app.retrieval.embed import HashEmbedder
    from app.retrieval.pipeline import AcademicRetrievalPipeline, RetrievalConfig
    from app.retrieval.rerank import HeuristicReranker
    from app.retrieval.sample_corpus import build_sample_chunks
    from app.retrieval.stores import InMemoryVectorStore

    chunks = build_sample_chunks()
    by_id = {c.id: c for c in chunks}
    ablation_queries = [
        ("LLM 微调用了多少张 A100，学习率和 batch size 是多少？", "llm:setup"),
        ("ViT 在 CIFAR-100 上的准确率是多少？", "vit:results"),
        ("Conformer 语音识别用了什么显卡，显存占用多少？", "asr:hardware"),
        ("ASR 实验里 warmup 设成多少步，训练多少个 epoch？", "asr:setup"),
    ]
    started = time.perf_counter()
    pipe = AcademicRetrievalPipeline(
        chunks, embedder=HashEmbedder(), reranker=HeuristicReranker(),
        config=RetrievalConfig(final_top_k=5),
    ).build()
    build_ms = _elapsed_ms(started)
    query = "微调实验用了多少张 A100，显存占用和吞吐是多少？"
    started = time.perf_counter()
    result = pipe.search(query, top_k=5)
    elapsed = _elapsed_ms(started)
    hits = result.get("hits") or []
    top = hits[0] if hits else {}

    # 离线消融：BM25-only / Dense-only / RRF-only / RRF+Rerank
    bm25 = BM25Index().build(chunks)
    dense = InMemoryVectorStore()
    embedder = HashEmbedder()
    dense.create_collection(embedder.dim, recreate=True)
    dense.upsert(chunks, embedder.embed([c.text for c in chunks]))
    rrf_pipe = AcademicRetrievalPipeline(
        chunks, embedder=embedder, reranker=HeuristicReranker(),
        config=RetrievalConfig(final_top_k=5, use_rerank=False),
    ).build()

    methods = {
        "bm25_only": lambda q: bm25.search(q, top_k=5)[0].chunk_id,
        "dense_only_hash": lambda q: dense.search(embedder.embed_one(q), top_k=5)[0].chunk_id,
        "rrf_only": lambda q: rrf_pipe.search(q, top_k=5)["hits"][0]["id"],
        "rrf_rerank": lambda q: pipe.search(q, top_k=5)["hits"][0]["id"],
    }
    ablation: dict[str, Any] = {}
    for name, fn in methods.items():
        started = time.perf_counter()
        tops = [fn(q) for q, _expected in ablation_queries]
        total_ms = _elapsed_ms(started)
        hits_at_1 = sum(1 for (actual, (_q, expected)) in zip(tops, ablation_queries) if actual == expected)
        ablation[name] = {
            "hit_at_1": round(hits_at_1 / len(ablation_queries), 3),
            "hits": hits_at_1,
            "total": len(ablation_queries),
            "avg_ms": round(total_ms / len(ablation_queries), 2),
            "top_chunks": tops,
        }

    return {
        "status": "pass" if top.get("id") == "llm:hardware" else "fail",
        "build_ms": build_ms,
        "search_ms": elapsed,
        "top_id": top.get("id") or "",
        "top_doc": top.get("doc_id") or "",
        "top_score": top.get("score"),
        "stages": result.get("stages") or {},
        "ablation": ablation,
    }


def _benchmark_dedup() -> dict[str, Any]:
    from app.agents.dedup import DUPLICATE, PaperDoc, compare_papers

    a = PaperDoc.from_version_chain("arxiv:1706.03762v1")
    b = PaperDoc.from_version_chain("arxiv:1706.03762v7")
    started = time.perf_counter()
    result = compare_papers(a, b, use_llm=False, api_key="", base_url="")
    elapsed = _elapsed_ms(started)
    return {
        "status": "pass" if result.get("verdict") == DUPLICATE else "fail",
        "elapsed_ms": elapsed,
        "verdict": result.get("verdict"),
        "similarity": result.get("similarity"),
        "engine": (result.get("engine") or {}),
    }


def _make_scanned_pdf(path: Path) -> Path:
    import pymupdf as pm
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1654, 2339), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 100)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default(size=80)
    draw.text((110, 360), "RESEARCH ASSISTANT", font=font, fill="black")
    draw.text((110, 620), "OCR EVALUATION 2026", font=font, fill="black")
    draw.text((110, 860), "STRUCTURED RESTORATION", font=font, fill="black")
    png = path.with_suffix(".png")
    image.save(png)
    doc = pm.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(page.rect, filename=str(png))
    doc.save(str(path))
    doc.close()
    png.unlink(missing_ok=True)
    return path


def _benchmark_ocr(tmp_dir: Path) -> dict[str, Any]:
    from app.config import get_settings
    from app.parsing.ocr import _tesseract_cmd
    from app.parsing.pipeline import parse_pdf
    from app.rag.memory import MemoryMonitor

    if not _tesseract_cmd():
        return {"status": "skipped", "reason": "Tesseract 未安装"}
    path = _make_scanned_pdf(tmp_dir / "scanned_eval.pdf")
    previous = os.environ.get("OCR_LANG")
    os.environ["OCR_LANG"] = "eng"
    get_settings.cache_clear()
    monitor = MemoryMonitor(trace=True, label="eval_ocr")
    tracemalloc.reset_peak()
    started = time.perf_counter()
    try:
        result = parse_pdf(path, ocr="tesseract", dpi=200)
        elapsed = _elapsed_ms(started)
        snap = monitor.snapshot("after_ocr")
    finally:
        if previous is None:
            os.environ.pop("OCR_LANG", None)
        else:
            os.environ["OCR_LANG"] = previous
        get_settings.cache_clear()
    blocks = [b for b in result.blocks if b.source == "tesseract"]
    text = " ".join(b.text.upper() for b in blocks)
    conf = [b.confidence for b in blocks if b.confidence > 0]
    expected = ("RESEARCH", "ASSISTANT", "OCR", "EVALUATION", "2026", "STRUCTURED")
    ok = all(tok in text for tok in expected) and len(blocks) >= 2
    return {
        "status": "pass" if ok else "fail",
        "elapsed_ms": elapsed,
        "peak_alloc_mb": round(snap.peak_mb or 0.0, 2),
        "blocks": len(blocks),
        "mean_confidence": round(sum(conf) / len(conf), 3) if conf else 0.0,
        "pages": result.stats.get("pages", 0),
        "scanned_pages": result.stats.get("scanned_pages", 0),
    }


def _make_long_pdf(path: Path, pages: int = 541) -> Path:
    import pymupdf as pm

    doc = pm.open()
    for p in range(pages):
        ch = p // 10 + 1
        page = doc.new_page(width=595, height=842)
        if p % 10 == 0:
            page.insert_text((72, 100), f"{ch} Long Document Chapter {ch}", fontsize=20, fontname="hebo")
            page.insert_text((72, 140), f"{ch}.1 Core Section {ch}", fontsize=14, fontname="hebo")
        lines = [
            f"Page {p + 1} marker C{ch}P{p + 1}. This synthetic page belongs to",
            f"chapter {ch} and section {ch}.1. It exercises streaming parsing,",
            "paragraph chunking, sentence chunking, and tiered retrieval.",
            "The quick brown fox jumps over the lazy dog while the",
            "retrieval loader reads only the chunks selected for the query.",
        ]
        y = 190
        for line in lines:
            page.insert_text((72, y), line, fontsize=10, fontname="helv")
            y += 16
    doc.save(str(path))
    doc.close()
    return path


def _benchmark_long_document(tmp_dir: Path) -> dict[str, Any]:
    from app.rag.ingest import ingest_pdf
    from app.rag.memory import MemoryMonitor
    from app.rag.retrieval import TieredLoader
    from app.rag.store import ChunkIndex, LRUCache

    pdf = _make_long_pdf(tmp_dir / "long_541_eval.pdf")
    out = tmp_dir / "long_541_index"
    monitor = MemoryMonitor(trace=True, label="eval_ingest_541")
    tracemalloc.reset_peak()
    started = time.perf_counter()
    report = ingest_pdf(pdf, out, page_batch=24, doc_id="long_541", memory_limit_mb=1024, monitor=monitor)
    ingest_s = round(time.perf_counter() - started, 2)
    ingest_snap = monitor.snapshot("after_ingest")

    index = ChunkIndex.load(out / "index.json")
    loader = TieredLoader(index=index, base_dir=out, cache=LRUCache(max_bytes=4 << 20))
    seed = next(r for r in index.by_level("T0") if index.path_str_of(r).startswith("42 "))
    load_monitor = MemoryMonitor(trace=True, label="eval_load_541")
    tracemalloc.reset_peak()
    started = time.perf_counter()
    loaded = loader.load(
        "C42P415", seed_ids=[seed["id"]], token_budget=4000,
        top_chapters=2, top_sections=4, top_paras=6, detail_per_para=3,
    )
    load_ms = _elapsed_ms(started)
    load_snap = load_monitor.snapshot("after_load")
    hit = any(item.get("tier") == "L1" and "C42P415" in item.get("text", "")
              for item in loaded.get("items") or [])
    return {
        "status": "pass" if hit else "fail",
        "pages": 541,
        "ingest_seconds": ingest_s,
        "chunks": report.get("chunks", 0),
        "peak_alloc_mb": round(ingest_snap.peak_mb or 0.0, 2),
        "peak_rss_mb": round(ingest_snap.rss_mb or 0.0, 2) if hasattr(ingest_snap, "rss_mb") else None,
        "memory_limit_ok": bool((report.get("memory_limit") or {}).get("ok", False)),
        "tiered_load_ms": load_ms,
        "loaded_tokens": loaded.get("used_tokens"),
        "loaded_items": (loaded.get("io") or {}).get("loaded_items"),
        "target_hit": hit,
        "load_peak_alloc_mb": round(load_snap.peak_mb or 0.0, 2),
    }


def _benchmark_graph() -> dict[str, Any]:
    from app.citation_graph import build_result, demo_data

    data = demo_data()
    started = time.perf_counter()
    result = build_result(data)
    elapsed = _elapsed_ms(started)
    meta = result.get("meta") or {}
    return {
        "status": "pass" if meta.get("n_nodes") == 20 and meta.get("n_edges") == 32 else "fail",
        "elapsed_ms": elapsed,
        "nodes": meta.get("n_nodes"),
        "edges": meta.get("n_edges"),
        "communities": meta.get("n_communities"),
        "modularity": meta.get("modularity"),
        "keystone": [k.get("id") for k in (result.get("keystone") or [])[:3]],
    }


def _benchmark_agent_stream() -> dict[str, Any]:
    from app.agents import run_stream
    from app.memory import memory

    thread_id = f"eval-stream-{os.getpid()}"
    started = time.perf_counter()
    first_ms = None
    events: list[tuple[str, dict[str, Any]]] = []
    try:
        for event, data in run_stream("你好", thread_id=thread_id, user_id="evaluation"):
            if first_ms is None:
                first_ms = _elapsed_ms(started)
            events.append((event, data))
    finally:
        memory.clear(thread_id)
    total = _elapsed_ms(started)
    result = events[-1][1] if events and events[-1][0] == "result" else {}
    return {
        "status": "pass" if result.get("status") == "ok" else "fail",
        "first_event_ms": first_ms,
        "total_ms": total,
        "phases": sum(1 for e, _ in events if e == "phase"),
        "token_chunks": sum(1 for e, _ in events if e == "token"),
        "has_usage": bool(result.get("usage")),
        "has_budget": bool(result.get("budget")),
    }


def _collect_test_count() -> int:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q"],
            cwd=str(APP_DIR), capture_output=True, text=True, timeout=90,
        )
        if proc.returncode == 0:
            return sum(1 for line in proc.stdout.splitlines() if "::" in line)
    except Exception:  # noqa: BLE001
        pass
    return 0


def run_benchmarks(*, quick: bool = False) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="ra-eval-") as raw:
        tmp = Path(raw)
        tasks = [
            ("chart_tikz", _benchmark_chart_tikz),
            ("rag_hybrid", _benchmark_hybrid_rag),
            ("dedup_v1_v7", _benchmark_dedup),
            ("graph_20_papers", _benchmark_graph),
            ("agent_stream", _benchmark_agent_stream),
        ]
        for name, fn in tasks:
            try:
                metrics[name] = fn()
            except Exception as exc:  # noqa: BLE001
                metrics[name] = {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}
        if not quick:
            for name, fn in (
                ("ocr_scan", lambda: _benchmark_ocr(tmp)),
                ("long_document_541", lambda: _benchmark_long_document(tmp)),
            ):
                try:
                    metrics[name] = fn()
                except Exception as exc:  # noqa: BLE001
                    metrics[name] = {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}
        else:
            metrics["ocr_scan"] = {"status": "skipped", "reason": "--quick"}
            metrics["long_document_541"] = {"status": "skipped", "reason": "--quick"}

    passed = sum(1 for m in metrics.values() if m.get("status") == "pass")
    failed = sum(1 for m in metrics.values() if m.get("status") == "fail")
    skipped = sum(1 for m in metrics.values() if m.get("status") == "skipped")
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "summary": {
            "total": len(metrics), "passed": passed, "failed": failed,
            "skipped": skipped, "status": "pass" if failed == 0 else "fail",
            "tests_collected": _collect_test_count(),
        },
        "metrics": metrics,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    m = report["metrics"]
    env = report["environment"]
    summary = report["summary"]
    lines = [
        "# Research Assistant · 量化评测报告",
        "",
        f"> 生成时间：`{report['generated_at']}`",
        f"> 环境：Python `{env['python']}` · `{env['platform']}`",
        "",
        f"**基准总览：{summary['passed']} 通过 / {summary['failed']} 失败 / {summary['skipped']} 跳过**",
        f"**自动化测试：已收集 {summary.get('tests_collected', 0)} 项**",
        "",
        "## 核心指标",
        "",
        "| 评测项 | 状态 | 关键指标 |",
        "|---|---|---|",
    ]

    row = lambda name, status, detail: lines.append(f"| {name} | `{status}` | {detail} |")
    r = m.get("dedup_v1_v7") or {}
    row("v1/v7 语义去重", r.get("status"), f"verdict={_fmt(r.get('verdict'))} · similarity={_fmt(r.get('similarity'))} · {_fmt(r.get('elapsed_ms'))} ms")
    r = m.get("ocr_scan") or {}
    row("扫描件 OCR", r.get("status"), f"blocks={_fmt(r.get('blocks'))} · mean_conf={_fmt(r.get('mean_confidence'))} · {_fmt(r.get('elapsed_ms'))} ms" if r.get("status") != "skipped" else _fmt(r.get("reason")))
    r = m.get("long_document_541") or {}
    row("541 页长文档", r.get("status"), f"ingest={_fmt(r.get('ingest_seconds'))} s · heap={_fmt(r.get('peak_alloc_mb'))} MB · chunks={_fmt(r.get('chunks'))} · load={_fmt(r.get('tiered_load_ms'))} ms")
    r = m.get("rag_hybrid") or {}
    row("混合 RAG", r.get("status"), f"top={_fmt(r.get('top_id'))} · score={_fmt(r.get('top_score'))} · {_fmt(r.get('search_ms'))} ms")
    ab = r.get("ablation") or {}
    if ab:
        row("RAG 消融 Hit@1", "info", " · ".join(
            f"{name}={_fmt(v.get('hit_at_1'))}" for name, v in ab.items()
        ))
    r = m.get("graph_20_papers") or {}
    row("20 论文图谱", r.get("status"), f"nodes={_fmt(r.get('nodes'))} · edges={_fmt(r.get('edges'))} · communities={_fmt(r.get('communities'))} · {_fmt(r.get('elapsed_ms'))} ms")
    r = m.get("chart_tikz") or {}
    row("CSV→TikZ/pgfplots", r.get("status"), f"type={_fmt(r.get('chart_type'))} · chars={_fmt(r.get('tikz_chars'))} · {_fmt(r.get('elapsed_ms'))} ms")
    r = m.get("agent_stream") or {}
    row("Agent SSE 流式", r.get("status"), f"first={_fmt(r.get('first_event_ms'))} ms · total={_fmt(r.get('total_ms'))} ms · phases={_fmt(r.get('phases'))} · tokens={_fmt(r.get('token_chunks'))}")

    lines += [
        "",
        "## 详细数据",
        "",
        "```json",
        json.dumps(m, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 复现命令",
        "",
        "```bash",
        "cd apps/api",
        "python -m pytest -q",
        "python -m app.chart --selftest",
        "python -m app.evaluate",
        "```",
        "",
        "说明：OCR 在缺少 Tesseract 时明确标记 `skipped`；其余指标均为当前离线环境真实运行结果。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="运行离线量化评测并输出 Markdown/JSON 报告")
    ap.add_argument("--quick", action="store_true", help="跳过 541 页长文档与 OCR")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "EVALUATION.md"), help="Markdown 输出路径")
    ap.add_argument("--json-out", default=str(REPO_ROOT / "docs" / "evaluation_report.json"), help="JSON 输出路径")
    args = ap.parse_args(argv)

    report = run_benchmarks(quick=args.quick)
    out = Path(args.out)
    json_out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(report), encoding="utf-8")
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    print(f"[eval] Markdown: {out}")
    print(f"[eval] JSON: {json_out}")
    return 0 if report["summary"]["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
