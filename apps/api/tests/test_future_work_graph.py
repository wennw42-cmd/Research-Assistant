"""引用图谱 Future Work：结论句、列表项与正文回退的集成测试。"""
from __future__ import annotations

from app import studio


def test_section_text_collects_nested_headings_and_list_items() -> None:
    reader = {
        "blocks": [
            {"type": "heading", "level": 1, "text": "7 Future Work"},
            {"type": "heading", "level": 2, "text": "Open directions"},
            {"type": "paragraph", "text": "We plan to evaluate multilingual robustness."},
            {"type": "list_item", "text": "Study adaptive sparsity on long documents."},
            {"type": "heading", "level": 1, "text": "References"},
            {"type": "paragraph", "text": "Should not be included."},
        ]
    }
    text = studio._section_text(reader, studio._FUTURE_HEADING_RE)
    assert "multilingual robustness" in text
    assert "adaptive sparsity" in text
    assert "Should not be included" not in text


def test_future_work_uses_conclusion_and_body_fallbacks(monkeypatch) -> None:
    papers = [
        {"id": "p1", "title": "Transformer Follow-up", "year": 2017, "abstract": ""},
        {"id": "p2", "title": "Multilingual Follow-up", "year": 2021, "abstract": ""},
        {"id": "p3", "title": "Inline Future Work", "year": 2022, "abstract": ""},
    ]
    readers = {
        "p1": {
            "blocks": [
                {"type": "heading", "level": 1, "text": "Conclusion"},
                {
                    "type": "paragraph",
                    "text": (
                        "We plan to extend the Transformer to long documents. "
                        "We intend to make the code we used to train and evaluate our models available soon."
                    ),
                },
            ]
        },
        "p2": {
            "blocks": [
                {"type": "heading", "level": 1, "text": "Conclusion"},
                {
                    "type": "paragraph",
                    "text": "Future work will evaluate adaptive sparsity on multilingual corpora.",
                },
            ]
        },
        "p3": {
            "blocks": [
                {"type": "heading", "level": 1, "text": "4 Experiments"},
                {
                    "type": "paragraph",
                    "text": "We plan to investigate sparse attention in future work.",
                },
            ]
        },
    }
    monkeypatch.setattr(studio, "_ready", lambda paper_ids=None: papers)
    monkeypatch.setattr(studio, "_reader", lambda pid: readers[pid])

    result = studio.future_work()
    ideas = [item["idea"].lower() for item in result["open_directions"]]

    assert result["stats"] == {"papers": 3, "with_future": 3}
    assert any("extend the transformer" in idea for idea in ideas)
    assert any("adaptive sparsity" in idea for idea in ideas)
    assert any("sparse attention" in idea for idea in ideas)
    assert not any("code" in idea for idea in ideas)