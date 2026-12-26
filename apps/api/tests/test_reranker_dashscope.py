"""DashScope 原生 Rerank 适配与配置读取测试。"""
from __future__ import annotations

from types import SimpleNamespace

import httpx

from app.retrieval import rerank


class _FakeResponse:
    def __init__(self, data: dict) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._data


class _FakeClient:
    captured: dict = {}

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def post(self, url: str, headers: dict, json: dict) -> _FakeResponse:
        type(self).captured = {"url": url, "headers": headers, "json": json}
        return _FakeResponse({
            "output": {
                "results": [
                    {"index": 0, "relevance_score": 0.91},
                    {"index": 1, "relevance_score": 0.08},
                ]
            }
        })


def test_dashscope_url_from_compatible_base() -> None:
    assert rerank._dashscope_rerank_url(
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ) == "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    assert rerank._dashscope_rerank_url(
        "https://ws.cn-beijing.maas.aliyuncs.com/api/v1"
    ) == "https://ws.cn-beijing.maas.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    assert rerank._dashscope_rerank_url("https://api.example.com/v1") == ""


def test_cross_encoder_uses_dashscope_native_api(monkeypatch) -> None:
    settings = SimpleNamespace(
        RERANK_BASE_URL="",
        RERANK_MODEL="bge-reranker-v2-m3",
        EMBEDDING_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1",
        EMBEDDING_API_KEY="test-key",
        LLM_API_KEY="",
    )
    monkeypatch.setattr("app.config.get_settings", lambda: settings)
    monkeypatch.setattr(httpx, "Client", _FakeClient)

    engine = rerank.CrossEncoderReranker()
    assert engine.model == "qwen3-rerank"
    scores = engine._call("what is attention?", ["attention paper", "cats"])

    assert scores == [0.91, 0.08]
    captured = _FakeClient.captured
    assert captured["url"].endswith("/api/v1/services/rerank/text-rerank/text-rerank")
    assert captured["json"]["model"] == "qwen3-rerank"
    assert captured["json"]["input"]["query"] == "what is attention?"
    assert captured["json"]["parameters"]["top_n"] == 2