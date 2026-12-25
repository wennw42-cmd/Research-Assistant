"""HTTP 端到端闭环：上传 → 解析 → 阅读器 → 问答 → 图谱 → 写作 → 版本/复现性对比。"""
from __future__ import annotations

import time
from pathlib import Path

import pytest


def _make_pdf_bytes(title: str, paragraphs: list[str], references: list[str]) -> bytes:
    import pymupdf as pm

    doc = pm.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 70), title, fontsize=18, fontname="hebo")
    y = 105
    for paragraph in paragraphs:
        page.insert_textbox(pm.Rect(60, y, 535, y + 65), paragraph, fontsize=10.5, fontname="helv")
        y += 78
    if references:
        page.insert_text((60, y + 8), "References", fontsize=13, fontname="hebo")
        y += 32
        for ref in references:
            page.insert_textbox(pm.Rect(60, y, 535, y + 35), ref, fontsize=9.5, fontname="helv")
            y += 38
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def isolated_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LIBRARY_PATH", str(tmp_path / "library"))
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "")
    monkeypatch.setenv("RERANK_BASE_URL", "")
    monkeypatch.setenv("GITHUB_TOKEN", "")
    monkeypatch.setenv("RECOMMEND_INTERVAL_HOURS", "0")
    from app.config import get_settings

    get_settings.cache_clear()
    from app import history, library

    history._READY.clear()
    library._bump()
    library.init()
    history.init_db()
    yield tmp_path
    library._bump()
    get_settings.cache_clear()


def _wait_ready(client, paper_ids: list[str], timeout: float = 30.0) -> list[dict]:
    deadline = time.time() + timeout
    last = []
    while time.time() < deadline:
        last = [client.get(f"/api/papers/{pid}").json() for pid in paper_ids]
        if all(p.get("status") == "ready" for p in last):
            return last
        if any(p.get("status") == "failed" for p in last):
            raise AssertionError(f"文献解析失败：{last}")
        time.sleep(0.2)
    raise AssertionError(f"等待解析超时：{last}")


def test_full_http_workflow_with_version_and_reproducibility(isolated_app) -> None:
    from fastapi.testclient import TestClient

    from app.server import app

    pdf_v1 = _make_pdf_bytes(
        "Sparse Attention Test Paper",
        [
            "We propose Sparse Attention for long-context scientific documents.",
            "Version one reduces GPU memory from 16 GB to 6 GB on benchmark X.",
            "The first version uses four attention heads and dense blocks.",
        ],
        ["Sparse Attention Test Paper. Internal technical report."],
    )
    pdf_v7 = _make_pdf_bytes(
        "Sparse Attention Test Paper",
        [
            "We propose Sparse Attention for long-context scientific documents.",
            "Version seven reduces GPU memory from 16 GB to 4 GB on benchmark X.",
            "The final version uses eight attention heads and block sparsity.",
        ],
        ["Sparse Attention Test Paper. Revised technical report."],
    )

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["status"] == "ok"

        uploaded = client.post(
            "/api/papers/upload",
            files=[
                ("files", ("1706.99999v1.pdf", pdf_v1, "application/pdf")),
                ("files", ("1706.99999v7.pdf", pdf_v7, "application/pdf")),
            ],
        )
        assert uploaded.status_code == 200
        items = uploaded.json()["items"]
        assert len(items) == 2 and all(item.get("created") for item in items)
        ids = [item["paper"]["id"] for item in items]
        papers = _wait_ready(client, ids)
        versions = {p.get("version") for p in papers}
        assert versions == {"v1", "v7"}

        listed = client.get("/api/papers", params={"status": "ready"})
        assert listed.status_code == 200 and len(listed.json()["items"]) == 2

        reader = client.get(f"/api/papers/{ids[1]}/reader")
        assert reader.status_code == 200
        reader_data = reader.json()
        assert reader_data.get("blocks")
        pdf = client.get(f"/api/papers/{ids[1]}/file")
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF-")
        md = client.get(f"/api/papers/{ids[1]}/markdown").json()
        assert "Sparse Attention Test Paper" in md["markdown"]

        qa = client.post("/api/qa", json={
            "query": "How much GPU memory does the method use?",
            "paper_ids": ids,
            "top_k": 4,
        })
        assert qa.status_code == 200
        qa_data = qa.json()
        assert qa_data["evidence"]
        assert qa_data["answer"]
        assert qa_data["mode"] == "extractive"
        assert qa_data["verification"]["passed"] is True
        assert qa_data["index"]["store"] == "memory"
        assert qa_data["evidence"][0]["rank"] == 1
        assert "rrf" in qa_data["evidence"][0]

        compare = client.get(f"/api/papers/{ids[0]}/compare/{ids[1]}")
        assert compare.status_code == 200
        cmp_data = compare.json()
        assert cmp_data["verdict"] == "duplicate"
        assert set(cmp_data["paper_ids"].values()) == set(ids)
        assert "reproducibility" in cmp_data
        assert cmp_data["reproducibility"]["comparison"]["summary"]

        repro = client.get(f"/api/papers/{ids[1]}/reproducibility")
        assert repro.status_code == 200
        assert repro.json()["found"] is False

        graph = client.post("/api/graph", json={"paper_ids": ids, "topic": "sparse attention"})
        assert graph.status_code == 200
        graph_data = graph.json()
        assert graph_data["meta"]["n_nodes"] == 2

        survey = client.post("/api/graph/survey", json={"paper_ids": ids, "topic": "sparse attention"})
        assert survey.status_code == 200
        assert survey.json().get("stats")

        framework = client.post("/api/write/framework", json={
            "idea": "A survey of sparse attention methods for long scientific documents",
            "paper_ids": ids,
        })
        assert framework.status_code == 200
        assert framework.json().get("references")

        csv_data = (
            "model,memory\nDense,16\nSparse,4\n"
        ).encode("utf-8")
        chart = client.post(
            "/api/write/chart",
            files={"file": ("memory.csv", csv_data, "text/csv")},
            data={"title": "Memory Usage", "figure_no": "1", "format": "tikz"},
        )
        assert chart.status_code == 200
        chart_data = chart.json()
        assert chart_data["image_url"] == ""
        assert "\\documentclass" in chart_data["tikz"]["script"]

        status = client.get("/api/status").json()
        assert status["agent"]["max_parallel"] >= 1
        assert status["model"]["mock"] is True
        assert status["retrieval"]["vector_store"]
