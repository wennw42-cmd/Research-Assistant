"""CSV 图表 → TikZ/pgfplots 导出契约测试。"""
from __future__ import annotations

from pathlib import Path

import pytest

BS = chr(92)


CASES = [
    ("line", [{"year": "2020", "model": "A", "acc": "1"},
              {"year": "2021", "model": "A", "acc": "2"}], "line", "axis"),
    ("bar", [{"model": "A", "score": "1"},
             {"model": "B", "score": "2"}], "bar", "axis"),
    ("grouped_bar", [{"model": "A", "p": "1", "r": "2"},
                     {"model": "B", "p": "2", "r": "3"}], "grouped_bar", "axis"),
    ("scatter", [{"x": "1", "y": "2"},
                 {"x": "2", "y": "3"}], "scatter", "axis"),
    ("histogram", [{"v": str(i)} for i in range(1, 8)], "histogram", "axis"),
    ("radar", [{"e": "A", "m1": "1", "m2": "2", "m3": "3"},
               {"e": "B", "m1": "2", "m2": "1", "m3": "4"}], "radar", "polaraxis"),
    ("heatmap", [{"e": f"E{i}", "m1": str(i), "m2": str(i * 2), "m3": str(i * 3)}
                 for i in range(1, 11)], "heatmap", "axis"),
    ("bar_counts", [{"g": "A"}, {"g": "A"}, {"g": "B"}], "bar_counts", "axis"),
]


@pytest.mark.parametrize("name,rows,chart_type,environment", CASES)
def test_tikz_export_all_chart_types(name, rows, chart_type, environment) -> None:
    from app.chart import analyze

    out = analyze(rows, None, title=f"{name} plot")
    assert out["chart"]["type"] == chart_type
    assert out["formats"] == ["matplotlib", "tikz"]
    export = out["tikz"]
    assert export["format"] == "tikz"
    assert export["filename"] == "figure.tex"
    assert export["chart_type"] == chart_type
    assert export["run"].endswith("figure.tex")
    src = export["script"]
    assert BS + "documentclass" in src
    assert BS + "usepackage{pgfplots}" in src
    assert BS + "begin{" + environment + "}" in src
    assert BS + "end{" + environment + "}" in src
    assert BS + "addplot" in src
    assert BS + "end{document}" in src
    assert src.count("{") == src.count("}")
    assert out["exports"]["tikz"] == export


def test_tikz_cjk_and_special_character_escaping() -> None:
    from app.chart import analyze, demo_input

    demo = demo_input()
    out = analyze(demo["rows"], demo["schema"], title="模型准确率对比")
    src = out["tikz"]["script"]
    assert BS + "usepackage[UTF8]{ctex}" in src
    assert out["tikz"]["compiler"] == "xelatex"
    assert BS + "title{" not in src

    out2 = analyze(
        [{"model": "A&B_100%", "score": "1"}, {"model": "B#2", "score": "2"}],
        title="R&D_score",
    )
    src2 = out2["tikz"]["script"]
    assert "R" + BS + "&D" + BS + "_score" in src2
    assert "A" + BS + "&B" + BS + "_100" + BS + "%" in src2
    assert BS + "usepackage[UTF8]{ctex}" not in src2
    assert out2["tikz"]["compiler"] == "pdflatex"


def test_studio_chart_format_controls_preview(monkeypatch) -> None:
    from app import studio

    calls = []

    def fake_render(script):
        calls.append(script)
        return "/static/generated/charts/fake/figure.png"

    monkeypatch.setattr(studio, "_render_chart", fake_render)
    csv_text = "model,score" + chr(10) + "A,1" + chr(10) + "B,2" + chr(10)

    tikz_only = studio.chart(csv_text, title="Scores", fmt="tikz")
    assert tikz_only["selected_format"] == "tikz"
    assert tikz_only["image_url"] == ""
    assert tikz_only["preview_note"]
    assert tikz_only["tikz"]["script"].startswith(BS + "documentclass")
    assert calls == []

    both = studio.chart(csv_text, title="Scores", fmt="both")
    assert both["selected_format"] == "both"
    assert both["image_url"].endswith("figure.png")
    assert len(calls) == 1

    with pytest.raises(studio.StudioError):
        studio.chart(csv_text, fmt="pdf")


def test_write_chart_endpoint_accepts_tikz_format() -> None:
    from fastapi.testclient import TestClient

    from app.server import app

    csv_data = ("model,score" + chr(10) + "A,1" + chr(10) + "B,2" + chr(10)).encode("utf-8")
    with TestClient(app) as client:
        response = client.post(
            "/api/write/chart",
            files={"file": ("scores.csv", csv_data, "text/csv")},
            data={"title": "Scores", "figure_no": "1", "format": "tikz"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["selected_format"] == "tikz"
    assert data["image_url"] == ""
    assert data["tikz"]["filename"] == "figure.tex"
    assert BS + "begin{axis}" in data["tikz"]["script"]
    assert data["tikz"]["caption"] == data["caption"]

def test_chart_preview_url_resolves_under_mounted_static_dir(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from app import server, studio

    assert studio.STATIC_DIR == server.STATIC_DIR
    monkeypatch.setattr(studio, "STATIC_DIR", tmp_path)

    def fake_run(cmd, cwd, **kwargs):
        (Path(cwd) / "figure.png").write_bytes(b"fake-png")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(studio.subprocess, "run", fake_run)
    url = studio._render_chart("print('noop')")
    assert url.startswith("/static/generated/charts/")
    assert (tmp_path / url.removeprefix("/static/")).read_bytes() == b"fake-png"
