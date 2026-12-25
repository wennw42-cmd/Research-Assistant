"""Agent 工具真实链路回归：库检索、原文校验、外部检索、图谱、翻译与引用导出。"""
from __future__ import annotations

from types import SimpleNamespace


def test_hybrid_search_prefers_real_library(monkeypatch) -> None:
    from app.agents.tools import bridge
    from app.agents.tools.builtin import SearchArgs, hybrid_search
    from app.agents.tools.registry import RunContext

    monkeypatch.setattr(bridge, "ready_library_papers", lambda: [
        {"id": "p1", "title": "Paper One", "status": "ready"},
    ])
    monkeypatch.setattr(bridge, "resolve_scope", lambda ids: [])

    def fake_search(query, *, paper_ids=None, top_k=6):
        return {
            "evidence": [{
                "id": "p1:c0", "paper_id": "p1", "title": "Paper One",
                "section": "Introduction", "page": 2, "page_end": 2,
                "block_id": "b1", "block_ids": ["b1"], "bbox": [1, 2, 3, 4],
                "score": 0.93, "quote": "The Transformer uses self-attention.",
                "url": "/api/papers/p1/reader?anchor=b1", "section_type": "body",
            }],
            "engines": {"embedder": "bge-m3", "reranker": "cross-encoder"},
            "stages": {"dense_hits": 2, "sparse_hits": 3, "fused": 4, "rewrites": 1},
            "plan": {"intent": "method"}, "elapsed_ms": 7,
        }

    monkeypatch.setattr(bridge.library, "search", fake_search)
    env = hybrid_search(SearchArgs(query="self attention", top_k=2), RunContext())

    assert env["ok"] is True
    assert env["data"]["mode"] == "library"
    assert env["data"]["hits"][0]["doc_id"] == "p1"
    assert env["cited"][0]["block_id"] == "b1"
    assert env["metrics"]["strategy"] == "bm25+dense+rrf+rerank"
    assert env["metrics"]["mode"] == "library"


def test_quote_exists_uses_real_chunk_before_corpus(monkeypatch) -> None:
    from app.agents.tools import bridge

    monkeypatch.setattr(bridge.library, "get_chunk", lambda cid: {
        "id": cid, "text": "The exact quote appears in this indexed chunk.",
        "doc_ids": ["p1"], "block_ids": ["b1"],
    })
    monkeypatch.setattr(bridge, "resolve_paper", lambda doc_id: {"id": "p1", "title": "T"})

    good = {
        "doc_id": "p1", "block_id": "b1", "quote": "exact quote appears",
        "meta": {"chunk_id": "p1:c0"},
    }
    wrong_anchor = dict(good, block_id="b2")
    fake_quote = dict(good, quote="完全编造的句子 99999")

    assert bridge.quote_exists(good) is True
    assert bridge.quote_exists(wrong_anchor) is False
    assert bridge.quote_exists(fake_quote) is False
    # 解析工具自带的真实原文快照也可作为可校验证据来源
    assert bridge.quote_exists({
        "doc_id": "uploaded-doc", "block_id": "b9", "quote": "parsed sentence",
        "meta": {"source_text": "This parsed sentence came from the uploaded PDF."},
    }) is True


def test_verifier_checks_real_evidence_not_demo_corpus(monkeypatch) -> None:
    from app.agents.nodes import gates

    seen = []

    def fake_exists_batch(evidences):
        batch = list(evidences)
        seen.extend(batch)
        return [e["doc_id"] == "p1" and e["block_id"] == "b1" for e in batch]

    monkeypatch.setattr(gates, "quote_exists_batch", fake_exists_batch)
    monkeypatch.setattr(gates, "get_llm", lambda: SimpleNamespace(chat_json=lambda *a, **k: None))

    state = {
        "route": "rag",
        "answer": "Transformer 使用自注意力 [[ev:p1#b1]]。\n它适合并行训练。",
        "evidence": [{
            "doc_id": "p1", "block_id": "b1", "page": 2,
            "quote": "Transformer uses self-attention.", "meta": {"title": "Paper One"},
        }],
        "attachment_context": "",
    }
    out = gates.verify_node(state)

    assert seen and seen[0]["doc_id"] == "p1"
    assert out["verify"]["passed"] is True
    assert out["verify"]["quote_faithful"] is True


def test_external_search_falls_back_honestly(monkeypatch) -> None:
    from app.agents.tools import bridge

    monkeypatch.setattr(bridge, "_arxiv_papers", lambda q, n: (_ for _ in ()).throw(RuntimeError("offline")))
    out = bridge.external_search("Transformer", source="arxiv", limit=2)

    assert out["mode"] == "demo"
    assert out["papers"]
    assert any("回退演示候选" in w for w in out["warnings"])


def test_citation_graph_uses_real_studio_graph(monkeypatch) -> None:
    from app import studio
    from app.agents.tools import bridge
    from app.agents.tools.builtin import GraphArgs, build_citation_graph
    from app.agents.tools.registry import RunContext

    ready = [
        {"id": "p1", "title": "Paper 1", "status": "ready"},
        {"id": "p2", "title": "Paper 2", "status": "ready"},
    ]
    monkeypatch.setattr(bridge, "ready_library_papers", lambda: ready)
    monkeypatch.setattr(bridge, "resolve_scope", lambda ids: ["p1", "p2"])
    monkeypatch.setattr(studio, "build_graph", lambda scope: {
        "nodes": [
            {"id": "p1", "title": "Paper 1", "community": 0},
            {"id": "p2", "title": "Paper 2", "community": 1},
        ],
        "edges": [{"id": "e0", "source": "p2", "target": "p1", "weight": 1.0}],
        "keystone": [{"id": "p1", "score": 0.9}],
        "meta": {"n_nodes": 2, "n_edges": 1, "n_communities": 2,
                 "algorithms": {"community": "networkx.louvain_communities"}},
    })

    env = build_citation_graph(GraphArgs(seed_doc_ids=["p1", "p2"], depth=1), RunContext())

    assert env["ok"] is True
    assert env["data"]["mode"] == "library"
    assert env["metrics"]["algorithm"] == "networkx.louvain_communities"
    assert env["data"]["communities"] == {"p1": 0, "p2": 1}
    assert len(env["data"]["nodes"]) == 2


def test_translate_block_uses_real_translation_or_fails_honestly(monkeypatch) -> None:
    from app.agents.tools import bridge
    from app.agents.tools.builtin import TranslateArgs, translate_block
    from app.agents.tools.registry import RunContext

    monkeypatch.setattr(bridge, "get_block", lambda doc, bid: {
        "text": "Attention is all you need.", "page": 1, "bbox": [0, 0, 10, 10],
        "title": "Paper", "section": "Abstract", "source": "library",
    })
    monkeypatch.setattr(bridge, "translate_text", lambda text, **kw: "注意力就是你所需要的一切。")

    ok_env = translate_block(
        TranslateArgs(doc_id="p1", block_ids=["b1"], target_lang="zh", use_glossary=False),
        RunContext(),
    )
    assert ok_env["ok"] is True
    assert ok_env["data"]["translations"][0]["target_text"] == "注意力就是你所需要的一切。"
    assert ok_env["cited"][0]["page"] == 1

    def broken(*args, **kwargs):
        raise RuntimeError("MockLLM 无法真实翻译")

    monkeypatch.setattr(bridge, "translate_text", broken)
    fail_env = translate_block(
        TranslateArgs(doc_id="p1", block_ids=["b1"], target_lang="zh", use_glossary=False),
        RunContext(),
    )
    assert fail_env["ok"] is False
    assert "target_text" not in str(fail_env)


def test_export_latex_only_includes_cited_references(monkeypatch) -> None:
    from app.agents.tools import bridge
    from app.agents.tools.builtin import ExportArgs, export_latex
    from app.agents.tools.registry import RunContext

    monkeypatch.setattr(bridge, "bibtex_entry", lambda doc_id: (
        {"key": "p1_key", "entry": "@misc{p1_key,\n  title = {Paper One}\n}",
         "doc_id": doc_id, "source": "library", "title": "Paper One"}
        if doc_id == "p1" else None
    ))
    env = export_latex(ExportArgs(
        title="Survey",
        sections=["## Intro\nEvidence-backed claim [[ev:p1#b1]] and ghost [[ev:ghost#b2]]."],
    ), RunContext())

    assert env["ok"] is True
    assert env["metrics"]["resolved_citations"] == 1
    assert env["metrics"]["unresolved_citations"] == 1
    assert "\\cite{p1_key}" in env["data"]["latex"]
    assert "p1_key" in env["data"]["bibtex"]
    assert "ghost" not in env["data"]["bibtex"]
    assert env["data"]["unresolved_citations"] == ["ghost#b2"]


def test_library_answer_uses_grounded_verifier_and_maps_markers(monkeypatch) -> None:
    from app import grounded_qa, library
    from app.providers import llm as llm_provider

    evidence = [{
        "id": "p1:c0", "paper_id": "p1", "title": "Paper One", "section": "Intro",
        "page": 2, "page_end": 2, "block_id": "b1", "block_ids": ["b1"],
        "bbox": [1, 2, 3, 4], "score": 0.9,
        "quote": "The Transformer uses self-attention.", "url": "/reader",
        "section_type": "body",
    }]
    monkeypatch.setattr(library, "search", lambda query, **kw: {
        "query": query, "evidence": evidence, "engines": {"embedder": "test"},
        "stages": {"dense_hits": 1, "sparse_hits": 1}, "plan": {}, "elapsed_ms": 3,
    })
    monkeypatch.setattr(library, "get_settings", lambda: SimpleNamespace(
        use_mock_llm=False, LLM_MODEL="fake-model",
    ))
    monkeypatch.setattr(llm_provider, "get_llm", lambda settings=None: object())
    monkeypatch.setattr(grounded_qa, "answer_question", lambda query, context, **kw: {
        "answer": "Transformer 使用自注意力[来源:Paper One,2,p1:c0]。",
        "citations": [{"file": "Paper One", "page": 2, "chunk_id": "p1:c0",
                       "quote": "The Transformer uses self-attention."}],
        "confidence": 0.91, "missing": "",
    })

    out = library.answer("Transformer 使用什么机制？")

    assert out["mode"] == "grounded"
    assert "[E1]" in out["answer"]
    assert out["verification"]["passed"] is True
    assert out["verification"]["citations"][0]["chunk_id"] == "p1:c0"


def test_dedup_doc_uses_real_library_content(monkeypatch) -> None:
    from app.agents.tools import bridge

    papers = [
        {"id": "p1", "arxiv_id": "1706.03762v1", "base_id": "1706.03762",
         "title": "Attention Is All You Need", "abstract": "Real abstract",
         "version": "v1", "status": "ready"},
        {"id": "p7", "arxiv_id": "1706.03762v7", "base_id": "1706.03762",
         "title": "Attention Is All You Need", "abstract": "Newer abstract",
         "version": "v7", "status": "ready"},
    ]
    monkeypatch.setattr(bridge, "ready_library_papers", lambda: papers)
    monkeypatch.setattr(bridge.library, "reader", lambda pid: {
        "meta": {"title": "Attention Is All You Need"},
        "blocks": [
            {"id": "h1", "type": "heading", "text": "Introduction"},
            {"id": "b1", "type": "paragraph", "text": f"Body from {pid}."},
        ],
    })

    exact = bridge.resolve_paper("arxiv:1706.03762v7")
    doc = bridge.dedup_doc("p1")

    assert exact and exact["id"] == "p7"
    assert doc is not None
    assert doc.doc_id == "1706.03762v1"
    assert doc.sections and doc.sections[0].text == "Body from p1."
    assert doc.meta.get("source") == "library"
