"""RAG 可解释性与持久向量库配置回归。"""
from __future__ import annotations

from types import SimpleNamespace


def _sample_chunk_map():
    from app.retrieval.sample_corpus import build_sample_chunks

    return {c.id: c for c in build_sample_chunks()}


def test_pipeline_uses_configured_persistent_store(monkeypatch) -> None:
    from app import library
    from app.retrieval.stores import InMemoryVectorStore

    class FakePersistentStore(InMemoryVectorStore):
        name = "fake-persistent"

        def __init__(self):
            super().__init__()
            self.recreate_flags = []

        def create_collection(self, dim, *, recreate=False):
            self.recreate_flags.append(recreate)
            super().create_collection(dim, recreate=recreate)

    store = FakePersistentStore()
    monkeypatch.setattr(library, "_load_chunks", _sample_chunk_map)
    monkeypatch.setattr(library, "_library_store", lambda settings: store)
    monkeypatch.setattr(library, "get_settings", lambda: SimpleNamespace(
        VECTOR_STORE="qdrant", VECTOR_COLLECTION="test_collection",
        EMBEDDING_BACKEND="hash", RERANK_BACKEND="heuristic",
    ))
    library._bump()
    try:
        pipe, chunks = library._pipeline()
        diag = library._CACHE["diagnostics"]
    finally:
        library._bump()

    assert len(chunks) > 0 and pipe.store is store
    assert store.recreate_flags == [False]       # 持久库构建不应清空已有集合
    assert diag["store"] == "fake-persistent" and diag["persistent"] is True
    assert diag["vector_count"] == len(chunks)
    assert diag["embedding_degraded"] is True and diag["rerank_degraded"] is True
    assert any("local-hash" in w for w in diag["warnings"])
    assert any("启发式" in w for w in diag["warnings"])


def test_pipeline_falls_back_when_store_unavailable(monkeypatch) -> None:
    from app import library

    monkeypatch.setattr(library, "_load_chunks", _sample_chunk_map)
    monkeypatch.setattr(library, "_library_store", lambda settings: (_ for _ in ()).throw(RuntimeError("qdrant offline")))
    monkeypatch.setattr(library, "get_settings", lambda: SimpleNamespace(
        VECTOR_STORE="qdrant", VECTOR_COLLECTION="test_collection",
        EMBEDDING_BACKEND="hash", RERANK_BACKEND="heuristic",
    ))
    library._bump()
    try:
        pipe, _chunks = library._pipeline()
        diag = library._CACHE["diagnostics"]
    finally:
        library._bump()

    assert pipe.store.name == "memory"
    assert diag["store_requested"] == "qdrant" and diag["store"] == "memory"
    assert diag["persistent"] is False
    assert any("回退 memory" in w for w in diag["warnings"])


def test_library_search_returns_explainable_diagnostics(monkeypatch) -> None:
    from app import library

    monkeypatch.setattr(library, "_load_chunks", _sample_chunk_map)
    monkeypatch.setattr(library, "get_settings", lambda: SimpleNamespace(
        VECTOR_STORE="memory", VECTOR_COLLECTION="test_collection",
        EMBEDDING_BACKEND="hash", RERANK_BACKEND="heuristic",
    ))
    library._bump()
    try:
        result = library.search("微调实验用了多少张 A100？", top_k=5)
    finally:
        library._bump()

    assert result["evidence"]
    assert result["index"]["store"] == "memory"
    assert result["index"]["embedder"] == "local-hash"
    assert result["degraded"] is True
    assert result["warnings"]
    top = result["evidence"][0]
    assert top["rank"] == 1
    assert top["rrf"] is not None
    assert "features" in top and "ranks" in top
    assert "rewrites" in result["stages"]
    assert result["plan"].get("rewrites")


def test_integration_check_reports_unconfigured_services(monkeypatch) -> None:
    from app import config, integration_check

    monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(
        EMBEDDING_BASE_URL="", LLM_BASE_URL="", EMBEDDING_API_KEY="", LLM_API_KEY="",
        EMBEDDING_MODEL="bge-m3", RERANK_BASE_URL="", RERANK_MODEL="bge-reranker",
    ))
    report = integration_check.run_checks(qdrant_url="", include_remote=True)
    assert report["summary"]["status"] == "pass"
    assert report["summary"]["failed"] == 0
    assert report["checks"]["qdrant"]["status"] == "skipped"
    assert report["checks"]["embedding"]["status"] == "skipped"
    assert report["checks"]["rerank"]["status"] == "skipped"
