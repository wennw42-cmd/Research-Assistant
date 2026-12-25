"""真实模块桥接层：让 Agent Function Calling 不再停留在演示语料。

设计原则：
1. 有真实文献库时优先走真实库 / 解析结果 / 图谱 / 翻译 / 外部学术 API；
2. 真实数据不可用时才回退内置演示语料，并在返回值中明确 ``mode=demo``；
3. 证据卡必须保留 doc_id / block_id / page / bbox，供 Verifier 与前端溯源。
"""
from __future__ import annotations

import re
import urllib.parse
from typing import Any, Iterable, Mapping

from app import config, library
from app.agents.tools import corpus
from app.schemas import EvidenceCard
from app.utils import get_logger, short

log = get_logger("ra.tools.bridge")

_ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b", re.I)


# ───────────────────────────── 文献库解析 ─────────────────────────────

def ready_library_papers() -> list[dict[str, Any]]:
    """返回已解析完成的真实文献；库不可用时返回空列表。"""
    try:
        return library.list_papers(status="ready", limit=1000)
    except Exception as exc:  # noqa: BLE001
        log.warning("library list failed: %s", exc)
        return []


def resolve_paper(doc_id: str) -> dict[str, Any] | None:
    """按本地 paper id / arXiv id / arXiv 主干定位真实文献。"""
    did = str(doc_id or "").strip()
    if not did:
        return None
    raw = did.split(":", 1)[1].strip() if did.lower().startswith("arxiv:") else did
    ready = ready_library_papers()
    # 先精确匹配版本，避免 v1/v7 同时入库时总选到第一版
    for p in ready:
        if raw.lower() in {
            str(p.get("id") or "").lower(),
            str(p.get("arxiv_id") or "").lower(),
            str(p.get("base_id") or "").lower(),
        }:
            return p
    m = _ARXIV_ID_RE.search(raw)
    if m:
        base = m.group(1)
        for p in ready:
            if str(p.get("base_id") or "") == base or str(p.get("arxiv_id") or "").startswith(base):
                return p
    return None


def resolve_scope(doc_scope: Iterable[str] | None) -> list[str]:
    """把工具传入的 arXiv/本地 ID 统一映射成文献库 paper id。"""
    ids = [str(x).strip() for x in (doc_scope or []) if str(x).strip()]
    if not ids:
        return []
    ready = ready_library_papers()
    out: list[str] = []
    for raw in ids:
        for p in ready:
            known = {str(p.get("id") or ""), str(p.get("arxiv_id") or ""), str(p.get("base_id") or "")}
            if raw in known or (raw and any(k and k.startswith(raw) for k in known)):
                if p["id"] not in out:
                    out.append(p["id"])
                break
    return out


def _library_card(item: Mapping[str, Any]) -> EvidenceCard:
    block_ids = list(item.get("block_ids") or [])
    block_id = str(item.get("block_id") or (block_ids[0] if block_ids else "") or "")
    return EvidenceCard(
        doc_id=str(item.get("paper_id") or item.get("doc_id") or ""),
        block_id=block_id,
        quote=str(item.get("quote") or "").strip(),
        page=int(item.get("page") or 0) or None,
        bbox=[float(v) for v in (item.get("bbox") or [])] or None,
        score=float(item.get("score") or 0.0),
        meta={
            "title": str(item.get("title") or ""),
            "section": str(item.get("section") or ""),
            "page_end": item.get("page_end"),
            "section_type": str(item.get("section_type") or ""),
            "url": str(item.get("url") or ""),
            "chunk_id": str(item.get("id") or ""),
            "block_ids": block_ids,
            "source": "library",
        },
    )


def search_cards(query: str, *, top_k: int = 6,
                 doc_scope: Iterable[str] | None = None) -> dict[str, Any]:
    """真实文献库混合检索；库为空时明确降级到内置演示语料。"""
    query = str(query or "").strip()
    top_k = max(1, min(20, int(top_k or 6)))
    ready = ready_library_papers()
    warnings: list[str] = []

    if ready:
        scope = resolve_scope(doc_scope)
        if doc_scope and not scope:
            warnings.append("限定文献不在真实文献库中，已检索整个文献库")
        try:
            found = library.search(query, paper_ids=scope or None, top_k=top_k)
            cards = [_library_card(e) for e in (found.get("evidence") or []) if e.get("quote")]
            cards = [c for c in cards if c.doc_id and c.block_id]
            if cards:
                return {
                    "cards": cards,
                    "mode": "library",
                    "warnings": warnings,
                    "diagnostics": {
                        "engines": found.get("engines") or {},
                        "stages": found.get("stages") or {},
                        "plan": found.get("plan") or {},
                        "elapsed_ms": found.get("elapsed_ms") or 0,
                    },
                }
            warnings.append("真实文献库未召回相关证据")
            return {"cards": [], "mode": "library", "warnings": warnings,
                    "diagnostics": {"engines": found.get("engines") or {},
                                    "stages": found.get("stages") or {}, "plan": found.get("plan") or {}}}
        except Exception as exc:  # noqa: BLE001
            log.warning("library search failed, fallback demo: %s", exc)
            warnings.append(f"真实文献库检索失败（{type(exc).__name__}），回退演示语料")

    cards = corpus.hybrid_search(query, top_k=top_k, doc_scope=list(doc_scope or []) or None)
    if not ready:
        warnings.append("文献库暂无可检索论文，使用内置演示语料")
    return {
        "cards": cards,
        "mode": "demo",
        "warnings": warnings,
        "diagnostics": {"engines": {"sparse": "bm25", "dense": "hash-tfidf",
                                    "fusion": "weighted", "reranker": "demo"},
                        "stages": {"returned": len(cards)}},
    }


# ───────────────────────────── 证据块与原文校验 ─────────────────────────────

def get_block(doc_id: str, block_id: str) -> dict[str, Any] | None:
    """按 doc_id + block_id 读取真实阅读器块；不存在时再查演示语料。"""
    paper = resolve_paper(doc_id)
    if paper:
        try:
            reader = library.reader(paper["id"])
        except Exception:  # noqa: BLE001
            reader = {}
        for block in reader.get("blocks") or []:
            if str(block.get("id") or "") == str(block_id):
                return {
                    "doc_id": doc_id,
                    "paper_id": paper["id"],
                    "block_id": str(block_id),
                    "text": str(block.get("text") or block.get("caption") or ""),
                    "page": block.get("page"),
                    "bbox": block.get("bbox"),
                    "type": block.get("type") or "paragraph",
                    "section": block.get("section") or "",
                    "title": (reader.get("meta") or {}).get("title") or paper.get("title") or "",
                    "source": "library",
                }

    block = corpus.get_block(block_id, doc_id)
    if block:
        return {
            "doc_id": block["doc_id"],
            "paper_id": block["doc_id"],
            "block_id": block["block_id"],
            "text": block["text"],
            "page": block.get("page"),
            "bbox": block.get("bbox"),
            "type": "paragraph",
            "section": block.get("section") or "",
            "title": (corpus.DOCS.get(block["doc_id"]) or {}).get("title") or block["doc_id"],
            "source": "demo",
        }
    return None


def dedup_doc(doc_id: str) -> Any | None:
    """把真实库论文转成 PaperDoc；库内找不到时再回退演示版本链。"""
    raw = str(doc_id or "").strip()
    paper = resolve_paper(raw)
    if paper:
        try:
            reader = library.reader(paper["id"])
        except Exception:  # noqa: BLE001
            reader = {}
        heading = ""
        sections: list[dict[str, Any]] = []
        for block in reader.get("blocks") or []:
            kind = block.get("type")
            text = str(block.get("text") or "").strip()
            if kind in ("heading", "title"):
                if text:
                    heading = text
            elif kind in ("paragraph", "list_item", "table", "formula") and text:
                sections.append({
                    "id": str(block.get("id") or f"b{len(sections)}"),
                    "heading": heading,
                    "text": text,
                })
        from app.agents.dedup import PaperDoc

        return PaperDoc.from_dict({
            "doc_id": paper.get("arxiv_id") or paper.get("id") or raw,
            "title": paper.get("title") or reader.get("meta", {}).get("title") or raw,
            "abstract": paper.get("abstract") or "",
            "sections": sections,
            "version": paper.get("version") or paper.get("arxiv_id") or "",
            "paper_id": paper.get("id") or "",
            "source": "library",
        })

    from app.agents.dedup import PaperDoc

    if raw.lower().startswith("arxiv:"):
        return PaperDoc.from_version_chain(raw)
    if raw in corpus.DOCS:
        return PaperDoc.from_corpus(raw)
    return None


def _norm_quote(text: Any) -> str:
    value = str(text or "").strip()
    value = value.rstrip("…. ")
    value = value.replace("\u00ad", "").replace("\u200b", "")
    return re.sub(r"\s+", " ", value).strip().casefold()


def _quote_exists_one(evidence: Mapping[str, Any], cache: dict[str, Any]) -> bool:
    quote = _norm_quote(evidence.get("quote"))
    if len(quote) < 4:
        return False
    doc_id = str(evidence.get("doc_id") or "")
    block_id = str(evidence.get("block_id") or "")
    meta = evidence.get("meta") if isinstance(evidence.get("meta"), Mapping) else {}
    source_text = _norm_quote(meta.get("source_text"))
    if source_text and quote in source_text:
        return True

    # 优先用检索命中的 chunk 原文校验：chunk 可能跨块或含表格 Markdown，
    # 与单个 reader block 的纯文本不完全相同。
    chunk_id = str(meta.get("chunk_id") or evidence.get("chunk_id") or "")
    if chunk_id:
        chunks = cache.setdefault("chunks", {})
        if chunk_id not in chunks:
            try:
                chunks[chunk_id] = library.get_chunk(chunk_id)
            except Exception:  # noqa: BLE001
                chunks[chunk_id] = None
        chunk = chunks.get(chunk_id)
        if chunk:
            if quote in _norm_quote(chunk.get("text")):
                ids = [str(x) for x in (chunk.get("block_ids") or [])]
                return not block_id or not ids or block_id in ids

    papers = cache.setdefault("papers", {})
    if doc_id not in papers:
        papers[doc_id] = resolve_paper(doc_id)
    paper = papers.get(doc_id)
    if paper:
        readers = cache.setdefault("readers", {})
        pid = str(paper.get("id") or "")
        if pid not in readers:
            try:
                readers[pid] = library.reader(pid)
            except Exception:  # noqa: BLE001
                readers[pid] = None
        reader = readers.get(pid)
        if not reader:
            return False
        blocks = [b for b in (reader.get("blocks") or []) if str(b.get("text") or "").strip()]
        ids = {str(b.get("id") or "") for b in blocks}
        if block_id and block_id not in ids:
            return False
        if any(quote in _norm_quote(b.get("text")) for b in blocks):
            return True
        joined = _norm_quote(" ".join(str(b.get("text") or "") for b in blocks))
        return quote in joined

    blocks_cache = cache.setdefault("corpus_blocks", {})
    key = f"{doc_id}#{block_id}"
    if key not in blocks_cache:
        blocks_cache[key] = corpus.get_block(block_id, doc_id) if block_id else None
    block = blocks_cache.get(key)
    if block and quote in _norm_quote(block.get("text")):
        return True
    return bool(corpus.find_quote(str(evidence.get("quote") or "")))


def quote_exists(evidence: Mapping[str, Any]) -> bool:
    """校验单条证据 quote 是否能在真实原文或演示语料中字面定位。"""
    return _quote_exists_one(evidence, {})


def quote_exists_batch(evidences: Iterable[Mapping[str, Any]]) -> list[bool]:
    """批量校验证据：同一论文的 reader/chunk 只加载一次。"""
    cache: dict[str, Any] = {}
    return [_quote_exists_one(e, cache) for e in evidences]


# ───────────────────────────── 翻译 / 图谱 / 引用 ─────────────────────────────

def translate_text(text: str, *, target_lang: str, glossary: Mapping[str, Any] | None = None) -> str:
    """调用真实翻译模块；Mock 模式明确失败，不返回假译文。"""
    target = str(target_lang or "zh").lower()
    source = str(text or "").strip()
    if not source:
        raise ValueError("待翻译文本为空")
    if target == "zh":
        from app.translate import LLMTranslator, translate_paragraphs

        raw = translate_paragraphs(
            source, LLMTranslator(), glossary=dict(glossary or {}), max_unit_chars=600,
        )
        return "\n\n".join(str(p.get("zh") or "") for p in (raw.get("pairs") or [])).strip()
    if target == "en":
        from app.zh2en import LLMBackend, translate_document

        backend = LLMBackend()
        raw = translate_document(source, backend, extractor=backend,
                                 glossary=dict(glossary or {}))
        return str(raw.get("translation") or "").strip()
    raise ValueError(f"不支持的目标语言：{target_lang}")


def graph_bundle(seed_doc_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """真实库内引用图谱；少于两篇时回退演示图谱并明确标注。"""
    ready = ready_library_papers()
    if len(ready) >= 2:
        from app import studio

        seeds = resolve_scope(seed_doc_ids)
        warnings: list[str] = []
        scope: list[str] | None = seeds if len(seeds) >= 2 else None
        if seed_doc_ids and len(seeds) < 2:
            warnings.append("种子文献在真实库中不足 2 篇，已使用整个文献库建图")
        try:
            graph = studio.build_graph(scope)
            return {"mode": "library", "graph": graph, "warnings": warnings}
        except Exception as exc:  # noqa: BLE001
            log.warning("real graph build failed, fallback demo: %s", exc)
            warnings.append(f"真实图谱构建失败（{type(exc).__name__}），回退演示图谱")

    nodes = [
        {"id": d, "type": "paper", "title": meta.get("title", d), "year": meta.get("year")}
        for d, meta in corpus.DOCS.items()
    ]
    edges = [{"source": s, "target": t, "rel": r} for s, t, r in corpus.CITATION_EDGES]
    return {
        "mode": "demo",
        "graph": {
            "nodes": nodes,
            "edges": edges,
            "meta": {"n_nodes": len(nodes), "n_edges": len(edges), "n_communities": 0,
                     "algorithms": {"community": "demo-fixed-graph"}},
        },
        "warnings": ["真实文献库不足 2 篇，使用内置演示图谱"],
    }


def _latex_escape(value: Any) -> str:
    text = str(value or "")
    repl = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def _bib_key(doc_id: str, arxiv_id: str = "") -> str:
    raw = arxiv_id or doc_id or "ref"
    key = re.sub(r"[^A-Za-z0-9_]", "_", raw).strip("_")
    return key or "ref"


def bibtex_entry(doc_id: str) -> dict[str, Any] | None:
    """为真实文献或演示语料生成真实 BibTeX 条目；找不到返回 None。"""
    paper = resolve_paper(doc_id)
    if paper:
        arxiv_id = str(paper.get("arxiv_id") or "")
        authors = paper.get("authors") or []
        fields = [
            f"  title = {{{_latex_escape(paper.get('title') or paper.get('filename') or doc_id)}}}",
            f"  author = {{{_latex_escape(' and '.join(map(str, authors)))}}}" if authors else "",
            f"  year = {{{paper.get('year')}}}" if paper.get("year") else "",
            f"  eprint = {{{_latex_escape(arxiv_id)}}}" if arxiv_id else "",
            f"  url = {{https://arxiv.org/abs/{_latex_escape(arxiv_id)}}}" if arxiv_id else "",
        ]
        key = _bib_key(str(paper.get("id") or doc_id), arxiv_id)
        entry = "@misc{" + key + ",\n" + ",\n".join(x for x in fields if x) + "\n}"
        return {"key": key, "entry": entry, "doc_id": doc_id, "source": "library",
                "title": paper.get("title") or doc_id}

    meta = corpus.DOCS.get(doc_id)
    if meta:
        key = _bib_key(doc_id)
        fields = [
            f"  title = {{{_latex_escape(meta.get('title') or doc_id)}}}",
            f"  year = {{{meta.get('year')}}}" if meta.get("year") else "",
            f"  note = {{{_latex_escape(meta.get('venue') or 'demo corpus')}}}",
        ]
        entry = "@misc{" + key + ",\n" + ",\n".join(x for x in fields if x) + "\n}"
        return {"key": key, "entry": entry, "doc_id": doc_id, "source": "demo",
                "title": meta.get("title") or doc_id}
    return None


# ───────────────────────────── 外部学术检索 ─────────────────────────────

def _to_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _arxiv_papers(query: str, limit: int) -> list[dict[str, Any]]:
    from app import recommend as rec

    q = str(query or "").strip()
    if not q:
        return []
    # 已是 arXiv 查询语法时原样传递，否则做标题/摘要宽检索
    arxiv_query = q if re.search(r"\b(?:ti|au|abs|all|cat|submittedDate):", q) else f'all:"{q[:300]}"'
    papers = rec.fetch_arxiv(arxiv_query, max_results=max(1, min(10, int(limit))), days=0, timeout=20)
    return [{
        "source": "arxiv", "title": p.title, "abstract": p.abstract,
        "authors": p.authors, "categories": p.categories,
        "year": int(p.published[:4]) if p.published[:4].isdigit() else None,
        "published": p.published, "url": p.url, "arxiv_id": p.arxiv_id,
        "doi": "", "venue": "", "citation_count": 0,
    } for p in papers]


def _crossref_search(query: str, limit: int) -> list[dict[str, Any]]:
    from app.citation_audit import HttpClient, parse_crossref

    s = config.get_settings()
    client = HttpClient(timeout=20, mailto=s.CROSSREF_MAILTO)
    params = {"query.bibliographic": query, "rows": max(1, min(10, int(limit))),
              "select": "DOI,title,author,issued,container-title,is-referenced-by-count,URL"}
    if s.CROSSREF_MAILTO:
        params["mailto"] = s.CROSSREF_MAILTO
    payload = client.get_json("https://api.crossref.org/works?" + urllib.parse.urlencode(params))
    out = []
    for c in parse_crossref(payload):
        item = c.to_dict()
        item["arxiv_id"] = ""
        out.append(item)
    return out


def _s2_search(query: str, limit: int) -> list[dict[str, Any]]:
    from app.citation_audit import HttpClient, parse_s2_search

    s = config.get_settings()
    client = HttpClient(timeout=20, s2_key=s.SEMANTIC_SCHOLAR_KEY)
    client.s2_wait()
    params = urllib.parse.urlencode({
        "query": query, "limit": max(1, min(10, int(limit))),
        "fields": "paperId,title,year,venue,authors,externalIds,citationCount,url",
    })
    payload = client.get_json(
        "https://api.semanticscholar.org/graph/v1/paper/search?" + params,
        client.s2_headers(),
    )
    out = []
    for c in parse_s2_search(payload):
        item = c.to_dict()
        item["arxiv_id"] = ""
        out.append(item)
    return out


def _openalex_search(query: str, limit: int) -> list[dict[str, Any]]:
    from app.citation_audit import HttpClient

    s = config.get_settings()
    client = HttpClient(timeout=20, mailto=s.OPENALEX_MAILTO)
    params = {"search": query, "per-page": max(1, min(10, int(limit)))}
    if s.OPENALEX_MAILTO:
        params["mailto"] = s.OPENALEX_MAILTO
    payload = client.get_json("https://api.openalex.org/works?" + urllib.parse.urlencode(params))
    out: list[dict[str, Any]] = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        authors = [
            str(a.get("author", {}).get("display_name") or "")
            for a in (item.get("authorships") or []) if isinstance(a, dict)
        ]
        authors = [a for a in authors if a]
        location = item.get("primary_location") or {}
        venue = ((location.get("source") or {}).get("display_name") or "") if isinstance(location, dict) else ""
        url = str(item.get("doi") or (location.get("landing_page_url") if isinstance(location, dict) else "") or "")
        out.append({
            "source": "openalex", "title": _to_text(item.get("display_name")),
            "abstract": "", "authors": authors, "categories": [],
            "year": item.get("publication_year"), "venue": venue,
            "doi": str(item.get("doi") or ""), "url": url, "arxiv_id": "",
            "citation_count": int(item.get("cited_by_count") or 0),
        })
    return [x for x in out if x["title"]]


def external_search(query: str, *, source: str = "openalex", limit: int = 5) -> dict[str, Any]:
    """真实外部学术检索；网络/配置失败时回退演示候选并明确标注。"""
    q = _to_text(query)
    src = str(source or "openalex").strip().lower()
    warnings: list[str] = []
    if not q:
        return {"mode": "none", "source": src, "papers": [], "warnings": ["检索关键词为空"]}
    if config.get_settings().use_mock_llm:
        kw = q.lower()
        fallback = [p for p in corpus.PAPER_DB if kw[:4] in p["title"].lower() or
                    any(k in p["title"].lower() for k in ("transformer", "bert", "longformer") if k in kw)]
        return {
            "mode": "demo", "source": src,
            "papers": (fallback or list(corpus.PAPER_DB))[:max(1, min(10, int(limit)))],
            "warnings": ["Mock 离线模式：跳过外部网络检索，回退演示候选"],
        }
    searchers = {
        "arxiv": _arxiv_papers,
        "crossref": _crossref_search,
        "s2": _s2_search,
        "semantic_scholar": _s2_search,
        "semantic-scholar": _s2_search,
        "openalex": _openalex_search,
    }
    fn = searchers.get(src, _openalex_search)
    src = "semantic_scholar" if src in ("s2", "semantic-scholar") else src
    try:
        papers = fn(q, limit)
        if papers:
            return {"mode": "live", "source": src, "papers": papers, "warnings": []}
        warnings.append(f"{src} 未返回结果")
    except Exception as exc:  # noqa: BLE001
        log.warning("external search %s failed: %s", src, exc)
        warnings.append(f"{src} 检索失败（{type(exc).__name__}），回退演示候选")

    kw = q.lower()
    fallback = [p for p in corpus.PAPER_DB if kw[:4] in p["title"].lower() or
                any(k in p["title"].lower() for k in ("transformer", "bert", "longformer") if k in kw)]
    if not fallback:
        fallback = list(corpus.PAPER_DB)
    return {"mode": "demo", "source": src, "papers": fallback[:max(1, min(10, int(limit)))],
            "warnings": warnings or ["使用内置演示候选"]}
