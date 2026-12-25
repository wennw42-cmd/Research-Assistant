"""KaTeX 静态资源与公式渲染接线检查；不要求运行浏览器即可验证资源完整性。"""
from __future__ import annotations

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
STATIC = APP_ROOT / "app" / "static"
KATEX = STATIC / "vendor" / "katex"


def test_katex_assets_are_vendored_for_offline_use() -> None:
    assert (KATEX / "katex.min.js").is_file()
    assert (KATEX / "katex.min.css").is_file()
    assert (KATEX / "LICENSE").is_file()
    fonts = list((KATEX / "fonts").glob("*.woff2"))
    assert len(fonts) >= 10
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "/static/vendor/katex/katex.min.css" in index
    assert "/static/vendor/katex/katex.min.js" in index
    assert index.index("katex.min.js") < index.index("app.js")


def test_math_renderer_is_wired_in_reader_and_chat() -> None:
    app_js = (STATIC / "app.js").read_text(encoding="utf-8")
    research_js = (STATIC / "research.js").read_text(encoding="utf-8")
    assert "window.katex.render" in app_js
    assert "renderMathBlock" in app_js
    assert "renderMath: (text)" in app_js
    assert "renderMathBlock" in research_js
    assert "copyLatex" in research_js
    assert "renderRichText" in research_js
    # 阅读器公式块不再用 <pre> 直接显示 LaTeX
    assert "el('pre', { class: 'reader-formula'" not in research_js


def test_library_paths_survive_workspace_relocation(tmp_path, monkeypatch) -> None:
    from app import library

    pid = "moved-paper"
    paper_dir = tmp_path / pid
    paper_dir.mkdir()
    pdf = paper_dir / "original.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    (paper_dir / "reader.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(library, "library_dir", lambda: tmp_path)
    row = {
        "id": pid,
        "file_path": "Z:/old/workspace/original.pdf",
        "reader_path": "Z:/old/workspace/reader.json",
    }
    assert library._row_path(row, "file_path", "original.pdf", must_exist=True) == pdf.resolve()
    assert library._row_path(row, "reader_path", "reader.json") == (paper_dir / "reader.json").resolve()
