# Research Assistant · 量化评测报告

> 生成时间：`2026-12-26T15:36:02`
> 环境：Python `3.14.7` · `Windows-11-10.0.26300-SP0`

**基准总览：7 通过 / 0 失败 / 0 跳过**
**自动化测试：已收集 103 项**

## 核心指标

| 评测项 | 状态 | 关键指标 |
|---|---|---|
| v1/v7 语义去重 | `pass` | verdict=duplicate · similarity=0.896 · 4.78 ms |
| 扫描件 OCR | `pass` | blocks=3 · mean_conf=0.953 · 843.08 ms |
| 541 页长文档 | `pass` | ingest=2.53 s · heap=2.35 MB · chunks=708 · load=39.79 ms |
| 混合 RAG | `pass` | top=llm:hardware · score=0.77 · 8.37 ms |
| RAG 消融 Hit@1 | `info` | bm25_only=0.75 · dense_only_hash=0.25 · rrf_only=1 · rrf_rerank=1 |
| 20 论文图谱 | `pass` | nodes=20 · edges=32 · communities=4 · 9.1 ms |
| CSV→TikZ/pgfplots | `pass` | type=line · chars=1378 · 8.43 ms |
| Agent SSE 流式 | `pass` | first=62.78 ms · total=98.92 ms · phases=4 · tokens=52 |

## 详细数据

```json
{
  "chart_tikz": {
    "status": "pass",
    "elapsed_ms": 8.43,
    "chart_type": "line",
    "tikz_chars": 1378
  },
  "rag_hybrid": {
    "status": "pass",
    "build_ms": 6.96,
    "search_ms": 8.37,
    "top_id": "llm:hardware",
    "top_doc": "doc_llm_ft",
    "top_score": 0.77,
    "stages": {
      "rewrites": 4,
      "runs": 8,
      "dense_hits": 5,
      "sparse_hits": 5,
      "fused": 5,
      "reranked": 5,
      "filter": "section_type∈['experimental_setup', 'hardware', 'implementation', 'training_details', 'appendix', 'reproducibility']",
      "filter_relaxed": true
    },
    "ablation": {
      "bm25_only": {
        "hit_at_1": 0.75,
        "hits": 3,
        "total": 4,
        "avg_ms": 0.08,
        "top_chunks": [
          "llm:setup",
          "vit:results",
          "asr:abstract",
          "asr:setup"
        ]
      },
      "dense_only_hash": {
        "hit_at_1": 0.25,
        "hits": 1,
        "total": 4,
        "avg_ms": 1.52,
        "top_chunks": [
          "vit:setup",
          "vit:results",
          "asr:abstract",
          "llm:setup"
        ]
      },
      "rrf_only": {
        "hit_at_1": 1.0,
        "hits": 4,
        "total": 4,
        "avg_ms": 2.61,
        "top_chunks": [
          "llm:setup",
          "vit:results",
          "asr:hardware",
          "asr:setup"
        ]
      },
      "rrf_rerank": {
        "hit_at_1": 1.0,
        "hits": 4,
        "total": 4,
        "avg_ms": 2.9,
        "top_chunks": [
          "llm:setup",
          "vit:results",
          "asr:hardware",
          "asr:setup"
        ]
      }
    }
  },
  "dedup_v1_v7": {
    "status": "pass",
    "elapsed_ms": 4.78,
    "verdict": "duplicate",
    "similarity": 0.8964,
    "engine": {
      "embedding": "local-hash",
      "diff": "difflib"
    }
  },
  "graph_20_papers": {
    "status": "pass",
    "elapsed_ms": 9.1,
    "nodes": 20,
    "edges": 32,
    "communities": 4,
    "modularity": 0.4256,
    "keystone": [
      "bert",
      "att",
      "rag"
    ]
  },
  "agent_stream": {
    "status": "pass",
    "first_event_ms": 62.78,
    "total_ms": 98.92,
    "phases": 4,
    "token_chunks": 52,
    "has_usage": true,
    "has_budget": true
  },
  "ocr_scan": {
    "status": "pass",
    "elapsed_ms": 843.08,
    "peak_alloc_mb": 2.57,
    "blocks": 3,
    "mean_confidence": 0.953,
    "pages": 1,
    "scanned_pages": 1
  },
  "long_document_541": {
    "status": "pass",
    "pages": 541,
    "ingest_seconds": 2.53,
    "chunks": 708,
    "peak_alloc_mb": 2.35,
    "peak_rss_mb": 233.43,
    "memory_limit_ok": true,
    "tiered_load_ms": 39.79,
    "loaded_tokens": 2383,
    "loaded_items": 19,
    "target_hit": true,
    "load_peak_alloc_mb": 3.23
  }
}
```

## 复现命令

```bash
cd apps/api
python -m pytest -q
python -m app.chart --selftest
python -m app.evaluate
```

说明：OCR 在缺少 Tesseract 时明确标记 `skipped`；其余指标均为当前离线环境真实运行结果。
