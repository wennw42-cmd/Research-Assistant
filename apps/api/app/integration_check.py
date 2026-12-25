"""真实基础设施联调：Qdrant 持久向量库 + 可选远端 Embedding/Rerank。

用法：
    python -m app.integration_check --qdrant-url http://127.0.0.1:6333
    python -m app.integration_check --include-remote
    python -m app.integration_check --json-out ../../docs/integration_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from app import config


def _wait_qdrant(url: str, timeout: int = 45) -> None:
    from qdrant_client import QdrantClient

    deadline = time.time() + timeout
    last: Exception | None = None
    while time.time() < deadline:
        try:
            QdrantClient(url=url, timeout=3).get_collections()
            return
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0)
    raise RuntimeError(f"Qdrant 未就绪（{url}）：{last}")


def check_qdrant(url: str, collection: str | None = None, *,
                 timeout: int = 45) -> dict[str, Any]:
    """在真实 Qdrant 中建集合、写入、检索、重新连接验证持久化并清理。"""
    from app.retrieval.embed import HashEmbedder
    from app.retrieval.pipeline import AcademicRetrievalPipeline, RetrievalConfig
    from app.retrieval.rerank import HeuristicReranker
    from app.retrieval.sample_corpus import build_sample_chunks
    from app.retrieval.stores import QdrantVectorStore

    try:
        _wait_qdrant(url, timeout=timeout)
        suffix = uuid.uuid4().hex[:8]
        name = collection or f"ra_integration_{suffix}"
        chunks = build_sample_chunks()
        embedder = HashEmbedder()
        store = QdrantVectorStore(url=url, collection=name)
        started = time.perf_counter()
        pipe = AcademicRetrievalPipeline(
            chunks, store=store, embedder=embedder, reranker=HeuristicReranker(),
            config=RetrievalConfig(final_top_k=5),
        ).build(recreate=True)
        query = "LLM 微调用了多少张 A100，学习率和 batch size 是多少？"
        result = pipe.search(query, top_k=5)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        top = (result.get("hits") or [{}])[0]
        count = store.count()

        # 新建客户端模拟进程重启，验证数据确实持久化而非只在内存
        reopened = QdrantVectorStore(url=url, collection=name)
        reopened_count = reopened.count()
        reopened_hits = reopened.search(embedder.embed_one(query), top_k=3)
        reopened_top = reopened_hits[0].chunk_id if reopened_hits else ""

        try:
            store._cli.delete_collection(name)
        except Exception:  # noqa: BLE001
            pass
        ok = (
            top.get("id") == "llm:setup"
            and count == len(chunks)
            and reopened_count == len(chunks)
            and reopened_top in {c.id for c in chunks}
        )
        return {
            "status": "pass" if ok else "fail",
            "url": url,
            "collection": name,
            "chunks": len(chunks),
            "count": count,
            "reopened_count": reopened_count,
            "top_id": top.get("id") or "",
            "reopened_top_id": reopened_top,
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "fail", "url": url, "error": f"{type(exc).__name__}: {exc}"}


def _cos(a: list[float], b: list[float]) -> float:
    n = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / n if n else 0.0


def check_embedding() -> dict[str, Any]:
    s = config.get_settings()
    base_url = s.EMBEDDING_BASE_URL or s.LLM_BASE_URL
    api_key = s.EMBEDDING_API_KEY or s.LLM_API_KEY
    if not base_url or not api_key:
        return {
            "status": "skipped",
            "reason": "未配置 EMBEDDING_BASE_URL / EMBEDDING_API_KEY（或 LLM_* 兜底）",
        }
    from app.retrieval.embed import OpenAIEmbedder

    try:
        started = time.perf_counter()
        embedder = OpenAIEmbedder(
            base_url=base_url, api_key=api_key, model=s.EMBEDDING_MODEL, timeout=30,
        )
        texts = [
            "Sparse attention reduces GPU memory for long documents.",
            "Sparse attention lowers memory usage on long sequences.",
            "A cooking recipe with tomato and basil.",
        ]
        vecs = embedder.embed(texts)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        dim = len(vecs[0]) if vecs else 0
        sim_related = _cos(vecs[0], vecs[1])
        sim_unrelated = _cos(vecs[0], vecs[2])
        ok = len(vecs) == 3 and dim > 0 and all(math.isfinite(x) for v in vecs for x in v)
        return {
            "status": "pass" if ok else "fail",
            "model": s.EMBEDDING_MODEL,
            "dimension": dim,
            "related_cosine": round(sim_related, 4),
            "unrelated_cosine": round(sim_unrelated, 4),
            "related_higher": sim_related > sim_unrelated,
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}


def check_rerank() -> dict[str, Any]:
    s = config.get_settings()
    base_url = s.RERANK_BASE_URL or s.EMBEDDING_BASE_URL
    api_key = s.EMBEDDING_API_KEY or s.LLM_API_KEY
    if not base_url or not api_key:
        return {
            "status": "skipped",
            "reason": "未配置 RERANK_BASE_URL / EMBEDDING_BASE_URL 或 API Key",
        }
    from app.retrieval.rerank import CrossEncoderReranker, HeuristicReranker, RerankContext
    from app.retrieval.types import Chunk, FusedHit

    candidates = [
        FusedHit(chunk=Chunk(id="a", text="A100 80GB GPU memory and batch size 32."), rrf=0.03),
        FusedHit(chunk=Chunk(id="b", text="A cooking recipe with tomato and basil."), rrf=0.02),
        FusedHit(chunk=Chunk(id="c", text="Conformer ASR trained on 4 V100 GPUs."), rrf=0.01),
    ]
    try:
        started = time.perf_counter()
        reranker = CrossEncoderReranker(
            base_url=base_url, api_key=api_key, model=s.RERANK_MODEL,
            timeout=30, fallback=HeuristicReranker(),
        )
        ranked = reranker.rerank(
            candidates,
            RerankContext(query="A100 GPU memory and batch size", intent="hardware",
                          entities=["A100", "batch size"], numbers=[]),
            top_k=3,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        top_id = ranked[0].chunk.id if ranked else ""
        return {
            "status": "pass" if top_id == "a" else "fail",
            "model": s.RERANK_MODEL,
            "top_id": top_id,
            "scores": [{"id": h.chunk.id, "score": h.score} for h in ranked],
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}


def run_checks(*, qdrant_url: str = "", include_remote: bool = False,
               qdrant_collection: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checks": {},
    }
    if qdrant_url:
        result["checks"]["qdrant"] = check_qdrant(qdrant_url, qdrant_collection)
    else:
        result["checks"]["qdrant"] = {"status": "skipped", "reason": "未指定 --qdrant-url"}
    if include_remote:
        result["checks"]["embedding"] = check_embedding()
        result["checks"]["rerank"] = check_rerank()
    else:
        result["checks"]["embedding"] = {"status": "skipped", "reason": "未指定 --include-remote"}
        result["checks"]["rerank"] = {"status": "skipped", "reason": "未指定 --include-remote"}
    checks = result["checks"].values()
    result["summary"] = {
        "passed": sum(1 for c in checks if c.get("status") == "pass"),
        "failed": sum(1 for c in checks if c.get("status") == "fail"),
        "skipped": sum(1 for c in checks if c.get("status") == "skipped"),
    }
    result["summary"]["status"] = "fail" if result["summary"]["failed"] else "pass"
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="真实 Qdrant/Embedding/Rerank 联调")
    ap.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", ""))
    ap.add_argument("--qdrant-collection", default="")
    ap.add_argument("--include-remote", action="store_true",
                    help="同时调用已配置的远端 Embedding / Rerank 服务")
    ap.add_argument("--strict", action="store_true", help="任何 skipped 也返回非零")
    ap.add_argument("--json-out", default="", help="报告 JSON 输出路径")
    args = ap.parse_args(argv)

    report = run_checks(
        qdrant_url=args.qdrant_url, include_remote=args.include_remote,
        qdrant_collection=args.qdrant_collection or None,
    )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["summary"]["failed"]:
        return 1
    if args.strict and report["summary"]["skipped"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
