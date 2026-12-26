"""GitHub 复现性分析与 v1/v7 联合版本对比测试。"""
from __future__ import annotations


def _snapshot(*, verified: bool = True) -> dict:
    readme = (
        "# Official implementation of Attention Is All You Need\n"
        "arXiv:1706.03762. Training code: train.py. Pretrained weights and checkpoints are released. "
        "Dataset download and data preparation scripts. Reproduce with requirements.txt and Docker. "
        "Inference and evaluation demo.py included."
        if verified else
        "# Some unrelated repository\nA small web utility without paper information."
    )
    return {
        "full_name": "demo-lab/attention",
        "details": {
            "stargazers_count": 1234, "forks_count": 80, "default_branch": "main",
            "license": {"spdx_id": "Apache-2.0"}, "archived": False,
            "created_at": "2020-01-01T00:00:00Z", "pushed_at": "2025-01-01T00:00:00Z",
            "description": "Official attention implementation", "topics": ["transformers"],
        },
        "readme": readme,
        "commits": [{
            "sha": "abcdef1234567890", "html_url": "https://github.com/demo-lab/attention/commit/abc",
            "commit": {"message": "Release v7\n", "author": {"date": "2025-01-01T00:00:00Z"}},
        }],
        "releases": [{
            "tag_name": "v1.0", "name": "Stable release",
            "published_at": "2024-12-01T00:00:00Z", "html_url": "https://github.com/demo-lab/attention/releases/v1.0",
        }],
        "languages": {"Python": 1000},
    }


def test_analyze_paper_verified_repository(monkeypatch) -> None:
    from app import reproducibility

    monkeypatch.setattr(reproducibility, "_extract_repo", lambda pid: ({
        "id": pid, "title": "Attention Is All You Need", "arxiv_id": "1706.03762v7",
        "version": "v7", "year": 2017, "abstract": "", "source_meta": {},
    }, "https://github.com/demo-lab/attention", "abstract"))
    monkeypatch.setattr(reproducibility, "_fetch_github_snapshot", lambda *a, **kw: _snapshot(verified=True))

    out = reproducibility.analyze_paper("p7", use_cache=False)
    assert out["found"] is True and out["verified"] is True
    assert out["confidence"] == "high"
    assert out["score"] >= 80
    assert {"training_code", "reproduce_script", "weights", "dataset"}.issubset(out["signals_present"])
    assert out["metadata"]["license"] == "Apache-2.0"
    assert out["metadata"]["latest_commit"]["sha"] == "abcdef123456"
    assert out["metadata"]["latest_release"]["tag"] == "v1.0"


def test_unverified_repository_is_capped_and_warned(monkeypatch) -> None:
    from app import reproducibility

    monkeypatch.setattr(reproducibility, "_extract_repo", lambda pid: ({
        "id": pid, "title": "Attention Is All You Need", "arxiv_id": "1706.03762v1",
        "version": "v1", "year": 2017, "abstract": "", "source_meta": {},
    }, "https://github.com/random/repo", "abstract"))
    monkeypatch.setattr(reproducibility, "_fetch_github_snapshot", lambda *a, **kw: _snapshot(verified=False))

    out = reproducibility.analyze_paper("p1", use_cache=False)
    assert out["found"] is True
    assert out["verified"] is False
    assert out["confidence"] == "low"
    assert out["score"] <= 45
    assert any("README 未命中" in w for w in out["warnings"])


def test_github_url_parsing() -> None:
    from app import reproducibility

    assert reproducibility.full_name_from_url("https://github.com/demo-lab/attention.git") == "demo-lab/attention"
    assert reproducibility.full_name_from_url("github.com/a/b") == "a/b"


def test_compare_reproducibility_added_repo_and_version_diff(monkeypatch) -> None:
    from app import reproducibility

    def fake_analyze(pid, **kwargs):
        if pid == "v1":
            return {
                "paper": {"id": "v1", "version": "v1", "title": "Attention"},
                "found": False, "verified": False, "confidence": "none", "score": 0,
                "repo_url": "", "full_name": "", "signals_present": [], "signals": [],
                "metadata": {}, "warnings": [],
            }
        return {
            "paper": {"id": "v7", "version": "v7", "title": "Attention"},
            "found": True, "verified": True, "confidence": "high", "score": 85,
            "repo_url": "https://github.com/demo-lab/attention",
            "full_name": "demo-lab/attention",
            "signals_present": ["verified", "training_code", "weights", "dataset"],
            "signals": [], "metadata": {}, "warnings": [],
        }

    monkeypatch.setattr(reproducibility, "analyze_paper", fake_analyze)
    out = reproducibility.compare_papers("v1", "v7", search_github=True)
    comp = out["comparison"]
    assert comp["repo_transition"] == "added"
    assert comp["score_delta"] == 85
    assert "training_code" in comp["added_signals"]
    assert "新增" in comp["summary"] and "仓库" in comp["summary"]
    assert any(d["heading"] == "GitHub 复现性" and d["change"] == "added" for d in comp["diff_detail"])


def test_library_compare_versions_merges_reproducibility(monkeypatch) -> None:
    from app import library
    from app.agents import dedup

    rows = {
        "p1": {"id": "p1", "status": "ready", "version": "v1"},
        "p7": {"id": "p7", "status": "ready", "version": "v7"},
    }
    monkeypatch.setattr(library, "_require", lambda pid: rows[pid])
    monkeypatch.setattr(library, "_doc_view", lambda row: {
        "doc_id": row["id"], "title": f"Paper {row['version']}", "abstract": "",
        "sections": [], "version": row["version"],
    })
    compare_kwargs = {}

    def fake_compare(a, b, **kwargs):
        compare_kwargs.update(kwargs)
        return {
            "verdict": "duplicate", "similarity": 0.9, "version_advice": "新版本更新",
            "diff_summary": "旧 → 新：小幅修订", "diff_detail": [],
        }

    monkeypatch.setattr(dedup, "compare_papers", fake_compare)
    captured = {}

    def fake_repro(a, b, *, search_github=False, **kw):
        captured.update({"a": a, "b": b, "search_github": search_github})
        return {
            "a": {}, "b": {},
            "comparison": {
                "summary": "新版新增可核验仓库 demo-lab/attention。",
                "diff_detail": [{"change": "added", "heading": "GitHub 复现性", "summary": "新增仓库"}],
            },
        }

    monkeypatch.setattr("app.reproducibility.compare_papers", fake_repro)
    out = library.compare_versions("p7", "p1", search_github=True)
    assert out["paper_ids"] == {"a": "p1", "b": "p7"}
    assert "api_key" not in compare_kwargs and "base_url" not in compare_kwargs
    assert captured == {"a": "p1", "b": "p7", "search_github": True}
    assert out["diff_detail"][-1]["heading"] == "GitHub 复现性"
    assert "新版新增可核验仓库" in out["diff_summary"]
    assert out["reproducibility"]["comparison"]["summary"].startswith("新版")


def test_reproducibility_http_endpoints(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from app import server

    monkeypatch.setattr(server.library, "compare_versions", lambda pid, other, *, search_github=False: {
        "verdict": "duplicate", "similarity": 0.9, "diff_summary": "", "diff_detail": [],
        "reproducibility": {"comparison": {"summary": "ok"}}, "forwarded": search_github,
    })
    monkeypatch.setattr(server.reproducibility, "analyze_paper", lambda pid, *, search_github=False: {
        "paper": {"id": pid}, "found": False, "search_github": search_github,
    })
    with TestClient(server.app) as client:
        compare = client.get("/api/papers/p1/compare/p7?search_github=true")
        single = client.get("/api/papers/p1/reproducibility?search_github=true")
    assert compare.status_code == 200 and compare.json()["forwarded"] is True
    assert single.status_code == 200 and single.json()["search_github"] is True


def test_agent_check_reproducibility_tool(monkeypatch) -> None:
    from app import reproducibility
    from app.agents.tools.builtin import ReproArgs, check_reproducibility
    from app.agents.tools.registry import RunContext

    monkeypatch.setattr(reproducibility, "analyze_paper", lambda pid, **kw: {
        "paper": {"id": pid}, "found": True, "verified": True,
        "score": 82, "confidence": "high",
        "signals_present": ["verified", "weights", "dataset"],
        "warnings": [], "search_github": kw.get("search_github", False),
    })
    env = check_reproducibility(ReproArgs(paper_id="p7"), RunContext())
    assert env["ok"] is True
    assert env["data"]["verified"] is True
    assert env["metrics"]["score"] == 82
    assert env["metrics"]["signals"] == 3
