"""GitHub 代码复现性分析与 v1/v7 联合版本报告。

原则：只报告真实 GitHub API/README 中可核验的信号；README 关键词仅作为
可解释证据线索（不宣称“绝对可复现”），并明确标注 verified=false 与 warnings。
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any

from app import config, library
from app import recommend as rec
from app.utils import get_logger, short

log = get_logger("ra.reproducibility")

APP_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = APP_DIR / "data" / "reproducibility_cache.json"
_SEARCH_CACHE_PATH = APP_DIR / "data" / "github_repo_search_cache.json"
_CACHE_LOCK = threading.Lock()
_CACHE_TTL_DAYS = 7
_GH_REPO_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)",
    re.I,
)

_SIGNAL_RULES: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "training_code": (
        "训练代码", 15,
        ("train.py", "training", "pre-train", "pretrain", "fine-tun", "optimizer", "loss function", "训练代码"),
    ),
    "reproduce_script": (
        "复现脚本/环境", 15,
        ("reproduce", "requirements.txt", "setup.py", "pyproject.toml", "environment.yml",
         "docker", "run.sh", "makefile", "pip install", "conda env", "一键复现"),
    ),
    "weights": (
        "权重/检查点", 15,
        ("checkpoint", "pretrained weight", "pre-trained weight", "model zoo", "huggingface",
         "safetensors", ".ckpt", ".pth", "weights", "模型权重", "权重"),
    ),
    "dataset": (
        "数据集/数据脚本", 10,
        ("dataset", "data preparation", "data download", "benchmark", "corpus",
         "dataloader", "数据集", "下载数据"),
    ),
    "inference_code": (
        "推理/评估代码", 8,
        ("inference", "demo.py", "evaluate", "evaluation", "eval.py", "run_inference", "推理", "评估"),
    ),
}


class ReproError(ValueError):
    pass


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _load_cache() -> dict[str, Any]:
    try:
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(CACHE_PATH)
    except OSError as exc:  # noqa: BLE001
        log.warning("reproducibility cache write failed: %s", exc)


def _cache_get(full_name: str) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        cache = _load_cache()
        item = cache.get(full_name)
        if not isinstance(item, dict):
            return None
        checked = _parse_time(item.get("checked_at"))
        if not checked or (datetime.now() - checked).days > _CACHE_TTL_DAYS:
            return None
        return item.get("snapshot")


def _cache_put(full_name: str, snapshot: dict[str, Any]) -> None:
    with _CACHE_LOCK:
        cache = _load_cache()
        cache[full_name] = {"checked_at": _now_iso(), "snapshot": snapshot}
        _save_cache(cache)


def full_name_from_url(url: str) -> str:
    m = _GH_REPO_RE.search(str(url or ""))
    if not m:
        raise ReproError(f"不是有效的 GitHub 仓库地址：{url}")
    owner, repo = m.group(1), m.group(2).rstrip(".")
    if repo.lower().endswith(".git"):
        repo = repo[:-4]
    return f"{owner}/{repo}"


def _github_headers(token: str, *, raw: bool = False) -> dict[str, str]:
    headers = {
        "User-Agent": "ResearchAssistant/0.1 (reproducibility)",
        "Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _gh_json(url: str, token: str, timeout: int) -> Any:
    raw = rec._http_get(url, timeout=timeout, headers=_github_headers(token))
    return json.loads(raw.decode("utf-8", "replace"))


def _gh_text(url: str, token: str, timeout: int) -> str:
    raw = rec._http_get(url, timeout=timeout, headers=_github_headers(token, raw=True))
    return raw[:250_000].decode("utf-8", errors="ignore")


def _fetch_github_snapshot(full_name: str, token: str = "", timeout: int = 10) -> dict[str, Any]:
    """拉取仓库页面元数据、README、最近 commit/release 与语言信息。"""
    api = "https://api.github.com"
    try:
        details = _gh_json(f"{api}/repos/{full_name}", token, timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ReproError(f"GitHub 仓库不存在：{full_name}") from exc
        if exc.code in (403, 429):
            raise ReproError("GitHub API 限流；可配置 GITHUB_TOKEN 提高配额") from exc
        raise ReproError(f"GitHub 仓库查询失败：HTTP {exc.code}") from exc
    except Exception as exc:  # noqa: BLE001
        raise ReproError(f"GitHub 仓库查询失败：{exc}") from exc

    def optional_json(path: str, default: Any) -> Any:
        try:
            return _gh_json(f"{api}/repos/{full_name}/{path}", token, timeout)
        except Exception:  # noqa: BLE001
            return default

    readme = ""
    try:
        readme = _gh_text(f"{api}/repos/{full_name}/readme", token, timeout)
    except Exception:  # noqa: BLE001
        readme = ""

    commits = optional_json("commits?per_page=5", [])
    releases = optional_json("releases?per_page=5", [])
    languages = optional_json("languages", {})
    return {
        "full_name": full_name,
        "details": details if isinstance(details, dict) else {},
        "readme": readme,
        "commits": commits if isinstance(commits, list) else [],
        "releases": releases if isinstance(releases, list) else [],
        "languages": languages if isinstance(languages, dict) else {},
    }


def _snapshot(full_name: str, *, token: str = "", timeout: int = 10,
              use_cache: bool = True) -> tuple[dict[str, Any], bool]:
    if use_cache:
        cached = _cache_get(full_name)
        if cached is not None:
            return cached, True
    snap = _fetch_github_snapshot(full_name, token=token, timeout=timeout)
    _cache_put(full_name, snap)
    return snap, False


def _extract_repo(pid: str) -> tuple[dict[str, Any], str, str]:
    paper = library.get_paper(pid)
    if paper is None:
        raise ReproError("文献不存在")
    row = library._fetch(pid)
    meta = library._json(row["meta_json"], {}) if row is not None else {}
    reader_text = ""
    try:
        reader = library.reader(pid)
        reader_text = "\n".join(
            str(b.get("text") or "") for b in (reader.get("blocks") or [])
            if b.get("type") in ("paragraph", "list_item", "title", "heading")
        )[:80_000]
    except Exception:  # noqa: BLE001
        reader_text = ""
    source_meta = paper.get("source_meta") or {}
    candidates = [
        (source_meta.get("code_url") or meta.get("code_url") or "", "metadata"),
        (meta.get("arxiv_comment") or "", "arxiv_comment"),
        (source_meta.get("arxiv_url") or "", "arxiv_url"),
        (paper.get("abstract") or "", "abstract"),
        (reader_text, "pdf_text"),
    ]
    url, source = rec.extract_code(*candidates)
    return paper, url, source


def _signal_hits(text: str) -> dict[str, list[str]]:
    low = (text or "").lower()
    out: dict[str, list[str]] = {}
    for name, (_label, _points, terms) in _SIGNAL_RULES.items():
        hits = [term for term in terms if term.lower() in low]
        if hits:
            out[name] = list(dict.fromkeys(hits))[:6]
    return out


def _analyze_snapshot(paper: dict[str, Any], url: str, source: str,
                      snapshot: dict[str, Any], *, cached: bool) -> dict[str, Any]:
    details = snapshot.get("details") or {}
    readme = str(snapshot.get("readme") or "")
    full_name = snapshot.get("full_name") or full_name_from_url(url)
    arxiv_id = str(paper.get("arxiv_id") or "")
    arxiv_base = re.sub(r"v\d+$", "", arxiv_id, flags=re.I)
    low_readme = readme.lower()
    arxiv_hit = bool(arxiv_id and (
        arxiv_id.lower() in low_readme or (arxiv_base and arxiv_base.lower() in low_readme)
    ))
    title_words = [w for w in rec._terms(paper.get("title") or "") if len(w) >= 3]
    title_hits = [w for w in title_words if w in low_readme]
    title_score = round(len(title_hits) / len(title_words), 3) if title_words else 0.0
    verified = bool(arxiv_hit or title_score >= 0.6)
    confidence = "high" if arxiv_hit else ("medium" if title_score >= 0.6 else "low")

    combined = "\n".join([
        readme,
        str(details.get("description") or ""),
        " ".join(map(str, details.get("topics") or [])),
        " ".join(snapshot.get("languages", {}).keys()),
    ])
    hits = _signal_hits(combined)
    commits = snapshot.get("commits") or []
    releases = snapshot.get("releases") or []
    latest_commit = None
    if commits and isinstance(commits[0], dict):
        c = commits[0]
        commit = c.get("commit") or {}
        latest_commit = {
            "sha": str(c.get("sha") or "")[:12],
            "message": short((commit.get("message") or "").splitlines()[0] if commit.get("message") else "", 120),
            "date": (commit.get("author") or {}).get("date") or "",
            "url": c.get("html_url") or "",
        }
    latest_release = None
    if releases and isinstance(releases[0], dict):
        r = releases[0]
        latest_release = {
            "tag": r.get("tag_name") or "",
            "name": r.get("name") or r.get("tag_name") or "",
            "published_at": r.get("published_at") or "",
            "url": r.get("html_url") or "",
        }

    signals: list[dict[str, Any]] = [{
        "name": "verified",
        "label": "README 关联核验",
        "present": verified,
        "score": 25,
        "evidence": ([f"README 命中 arXiv:{arxiv_id}"] if arxiv_hit else [])
        + ([f"标题词命中 {len(title_hits)}/{len(title_words)}"] if title_hits else []),
    }]
    score = 15 if details else 0
    if verified:
        score += 25
    for name, (label, points, _terms_) in _SIGNAL_RULES.items():
        present = name in hits
        signals.append({
            "name": name, "label": label, "present": present,
            "score": points, "evidence": hits.get(name) or [],
        })
        if present:
            score += points
    license_info = details.get("license") if isinstance(details.get("license"), dict) else {}
    license_id = str(license_info.get("spdx_id") or "")
    signals.append({
        "name": "license", "label": "开源许可证", "present": bool(license_id),
        "score": 5, "evidence": [license_id] if license_id else [],
    })
    if license_id:
        score += 5
    recency = bool((latest_commit and latest_commit.get("date")) or latest_release)
    signals.append({
        "name": "active_repo", "label": "近期可追溯提交/发布", "present": recency,
        "score": 10,
        "evidence": [x for x in (
            latest_commit.get("date") if latest_commit else "",
            latest_release.get("tag") if latest_release else "",
        ) if x],
    })
    if recency:
        score += 10
    if not verified:
        score = min(score, 45)

    warnings: list[str] = []
    if not verified:
        warnings.append("README 未命中 arXiv 编号或足够标题词，仓库归属仍需人工确认。")
    if not details:
        warnings.append("GitHub 元数据不完整，复现性评分仅供参考。")
    return {
        "repo_url": url,
        "full_name": full_name,
        "repo_source": source,
        "verified": verified,
        "confidence": confidence,
        "score": min(100, int(score)),
        "signals": signals,
        "signals_present": [s["name"] for s in signals if s["present"]],
        "metadata": {
            "stars": int(details.get("stargazers_count") or 0),
            "forks": int(details.get("forks_count") or 0),
            "license": license_id or None,
            "default_branch": details.get("default_branch") or "",
            "archived": bool(details.get("archived")),
            "created_at": details.get("created_at") or "",
            "pushed_at": details.get("pushed_at") or "",
            "description": details.get("description") or "",
            "languages": snapshot.get("languages") or {},
            "latest_commit": latest_commit,
            "latest_release": latest_release,
        },
        "verification": {
            "arxiv_id": arxiv_id,
            "arxiv_hit": arxiv_hit,
            "title_score": title_score,
            "title_hits": title_hits[:12],
        },
        "warnings": warnings,
        "cached": cached,
        "checked_at": _now_iso(),
    }


def analyze_paper(pid: str, *, search_github: bool = False,
                  token: str | None = None, timeout: int = 10,
                  use_cache: bool = True) -> dict[str, Any]:
    """分析单篇文献的 GitHub 复现性；search_github=True 时才执行仓库搜索。"""
    paper, url, source = _extract_repo(pid)
    warnings: list[str] = []
    if not url and search_github:
        settings = config.get_settings()
        gh_token = token if token is not None else (os.environ.get("GITHUB_TOKEN") or settings.GITHUB_TOKEN)
        try:
            client = rec.GitHubClient(token=gh_token, cache_path=_SEARCH_CACHE_PATH, timeout=timeout)
            target = rec.Paper(
                arxiv_id=str(paper.get("arxiv_id") or ""),
                title=str(paper.get("title") or ""),
                abstract=str(paper.get("abstract") or ""),
            )
            hit = client.find(target)
            if hit.get("url"):
                url = str(hit["url"])
                source = "github_search"
        except rec.FetchError as exc:
            warnings.append(str(exc))
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"GitHub 联网检索失败：{exc}")

    base = {
        "paper": {
            "id": pid,
            "title": paper.get("title") or pid,
            "arxiv_id": paper.get("arxiv_id") or "",
            "version": paper.get("version") or "",
            "year": paper.get("year"),
        },
        "search_github": bool(search_github),
        "checked_at": _now_iso(),
    }
    if not url:
        return {
            **base,
            "found": False,
            "verified": False,
            "confidence": "none",
            "score": 0,
            "repo_url": "",
            "full_name": "",
            "repo_source": "",
            "signals": [],
            "signals_present": [],
            "metadata": {},
            "warnings": warnings or [
                "未在论文摘要、批注或正文中发现 GitHub 仓库；可启用 search_github 联网查找。"
            ],
        }

    settings = config.get_settings()
    gh_token = token if token is not None else (os.environ.get("GITHUB_TOKEN") or settings.GITHUB_TOKEN)
    try:
        full_name = full_name_from_url(url)
        snapshot, cached = _snapshot(full_name, token=gh_token, timeout=timeout, use_cache=use_cache)
        analysis = _analyze_snapshot(paper, url, source or "metadata", snapshot, cached=cached)
        analysis["warnings"] = warnings + list(analysis.get("warnings") or [])
        return {"paper": base["paper"], "search_github": bool(search_github),
                "found": True, **analysis, "checked_at": _now_iso()}
    except ReproError as exc:
        return {
            **base,
            "found": True,
            "verified": False,
            "confidence": "low",
            "score": 0,
            "repo_url": url,
            "full_name": "",
            "repo_source": source or "metadata",
            "signals": [],
            "signals_present": [],
            "metadata": {},
            "warnings": warnings + [str(exc)],
        }


def _status(rep: dict[str, Any]) -> str:
    if not rep.get("found"):
        return "missing"
    if rep.get("verified"):
        return f"verified-{rep.get('confidence', 'medium')}"
    return "unverified"


def compare_papers(pid_a: str, pid_b: str, *, search_github: bool = False,
                   token: str | None = None, timeout: int = 10) -> dict[str, Any]:
    """联合分析两版论文的 GitHub 复现性，并产出可并入版本 diff 的条目。"""
    a = analyze_paper(pid_a, search_github=search_github, token=token, timeout=timeout)
    b = analyze_paper(pid_b, search_github=search_github, token=token, timeout=timeout)
    sa, sb = set(a.get("signals_present") or []), set(b.get("signals_present") or [])
    added = sorted(sb - sa)
    removed = sorted(sa - sb)
    score_delta = int(b.get("score") or 0) - int(a.get("score") or 0)
    if a.get("repo_url") and b.get("repo_url"):
        if a["repo_url"].lower() == b["repo_url"].lower():
            repo_transition = "same"
        else:
            repo_transition = "changed"
    elif b.get("repo_url"):
        repo_transition = "added"
    elif a.get("repo_url"):
        repo_transition = "removed"
    else:
        repo_transition = "none"

    signal_labels = {name: rule[0] for name, rule in _SIGNAL_RULES.items()}
    signal_labels.update({"verified": "README 关联核验", "license": "开源许可证", "active_repo": "近期提交/发布"})

    def changed_line(change: str, name: str) -> dict[str, Any]:
        if name == "verified":
            detail = "新增 GitHub README 关联核验" if change == "added" else "丢失 GitHub README 关联核验"
        elif name == "license":
            detail = "新增开源许可证声明" if change == "added" else "不再检测到开源许可证"
        elif name == "active_repo":
            detail = "检测到可追溯提交/发布" if change == "added" else "不再检测到提交/发布"
        else:
            detail = f"{'新增' if change == 'added' else '移除'}可核验信号：{signal_labels.get(name, name)}"
        return {"change": change, "heading": f"复现性 · {signal_labels.get(name, name)}", "summary": detail}

    diff_detail: list[dict[str, Any]] = []
    if repo_transition == "added":
        diff_detail.append({
            "change": "added", "heading": "GitHub 复现性",
            "summary": f"新增仓库 {b.get('repo_url')}（README 核验：{b.get('confidence')}，评分 {b.get('score')}）",
        })
    elif repo_transition == "removed":
        diff_detail.append({
            "change": "removed", "heading": "GitHub 复现性",
            "summary": f"新版未再检出仓库 {a.get('repo_url')}",
        })
    elif repo_transition == "changed":
        diff_detail.append({
            "change": "modified", "heading": "GitHub 复现性",
            "summary": f"仓库发生迁移：{a.get('repo_url')} → {b.get('repo_url')}",
        })
    for name in added:
        diff_detail.append(changed_line("added", name))
    for name in removed:
        diff_detail.append(changed_line("removed", name))

    if repo_transition == "none":
        summary = "两版论文均未发现可核验的 GitHub 仓库，暂不能给出代码复现性差异。"
    elif repo_transition == "added":
        summary = f"新版新增可核验仓库 {b.get('full_name')}（{b.get('confidence')}），复现性评分 +{score_delta}。"
    elif repo_transition == "removed":
        summary = f"旧版仓库 {a.get('full_name')} 在新版中未再检测到，评分变化 {score_delta:+d}。"
    elif repo_transition == "changed":
        summary = f"两版关联不同仓库：{a.get('full_name')} → {b.get('full_name')}，评分变化 {score_delta:+d}。"
    else:
        summary = f"两版指向同一仓库 {b.get('full_name')}，复现性评分变化 {score_delta:+d}。"
    if added:
        summary += " 新增信号：" + "、".join(signal_labels.get(x, x) for x in added) + "。"
    if removed:
        summary += " 减少信号：" + "、".join(signal_labels.get(x, x) for x in removed) + "。"

    return {
        "a": a,
        "b": b,
        "comparison": {
            "repo_transition": repo_transition,
            "same_repo": repo_transition == "same",
            "score_delta": score_delta,
            "added_signals": added,
            "removed_signals": removed,
            "added_signal_labels": [signal_labels.get(x, x) for x in added],
            "removed_signal_labels": [signal_labels.get(x, x) for x in removed],
            "summary": summary,
            "diff_detail": diff_detail,
        },
        "search_github": bool(search_github),
        "checked_at": _now_iso(),
    }
