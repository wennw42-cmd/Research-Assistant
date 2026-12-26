"""arXiv 标题检索：相关度排序、精确标题优先与推荐查询词过滤。"""
from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

from app import recommend as rec
from app import studio


def _paper(arxiv_id: str, title: str, published: str) -> rec.Paper:
    return rec.Paper(arxiv_id=arxiv_id, title=title, published=published)


def test_arxiv_url_supports_relevance_sort() -> None:
    query = parse_qs(urlsplit(rec._arxiv_url('ti:"x"', 5, sort_by="relevance")).query)
    assert query["sortBy"] == ["relevance"]
    assert query["sortOrder"] == ["descending"]


def test_fetch_arxiv_preserves_relevance_order(monkeypatch) -> None:
    classic = _paper("1706.03762", "Attention Is All You Need", "2017-06-12")
    newer = _paper("2609.13531", "Attention Is All You Need (to Avoid Spurious Oscillations)", "2026-09-11")
    monkeypatch.setattr(rec, "_http_get", lambda *args, **kwargs: b"<feed/>")
    monkeypatch.setattr(rec, "parse_arxiv_feed", lambda raw: [classic, newer])

    relevance = rec.fetch_arxiv("ti:test", max_results=2, days=0, sort_by="relevance")
    assert [p.arxiv_id for p in relevance] == ["1706.03762", "2609.13531"]

    recent = rec.fetch_arxiv("ti:test", max_results=2, days=0)
    assert [p.arxiv_id for p in recent] == ["2609.13531", "1706.03762"]


def test_search_arxiv_ranks_exact_title_first(monkeypatch) -> None:
    classic = _paper("1706.03762", "Attention Is All You Need", "2017-06-12")
    newer = _paper("2609.13531", "Attention Is All You Need (to Avoid Spurious Oscillations)", "2026-09-11")
    calls: list[dict] = []

    def fake_fetch(query: str, **kwargs):
        calls.append({"query": query, **kwargs})
        return [newer, classic]

    monkeypatch.setattr(studio.rec, "fetch_arxiv", fake_fetch)
    result = studio.search_arxiv("Attention Is All You Need", max_results=1, download=False)

    assert result["candidates"][0]["arxiv_id"] == "1706.03762"
    assert calls and calls[0]["sort_by"] == "relevance"


def test_download_references_picks_best_title_and_relevance_sort(monkeypatch) -> None:
    classic = _paper("1706.03762", "Attention Is All You Need", "2017-06-12")
    newer = _paper("2609.13531", "Attention Is All You Need (to Avoid Spurious Oscillations)", "2026-09-11")
    calls: list[dict] = []

    monkeypatch.setattr(
        studio.library,
        "reader",
        lambda pid: {"references": [{"text": "Vaswani et al. Attention Is All You Need. 2017."}]},
    )

    def fake_fetch(query: str, **kwargs):
        calls.append({"query": query, **kwargs})
        return [newer, classic]

    monkeypatch.setattr(studio.rec, "fetch_arxiv", fake_fetch)
    monkeypatch.setattr(
        studio,
        "download_arxiv",
        lambda arxiv_id: {"created": False, "paper": {"id": "existing"}, "arxiv": arxiv_id},
    )
    out = studio.download_references("p1", limit=1)

    assert calls and calls[0]["sort_by"] == "relevance"
    assert out["results"][0]["arxiv_id"] == "1706.03762"


def test_recommend_query_filters_generic_title_words() -> None:
    docs = [
        rec.LibraryDoc(
            doc_id="p1",
            title="Attention Is All You Need",
            abstract="We propose the best attention training method.",
        )
    ]
    query = rec.build_arxiv_query(docs, days=0)
    assert 'all:"attention"' in query
    assert 'all:"you"' not in query
    assert 'all:"need"' not in query
    assert 'all:"best"' not in query

def test_paper_from_arxiv_preserves_requested_version(monkeypatch) -> None:
    paper = _paper("1706.03762", "Attention Is All You Need", "2017-06-12")
    monkeypatch.setattr(studio.rec, "_http_get", lambda *args, **kwargs: b"<feed/>")
    monkeypatch.setattr(studio.rec, "parse_arxiv_feed", lambda raw: [paper])
    out = studio._paper_from_arxiv("1706.03762v7")
    assert out.arxiv_id == "1706.03762v7"