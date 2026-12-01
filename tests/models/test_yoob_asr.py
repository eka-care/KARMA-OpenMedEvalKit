"""YoobASR request shape, retry and per-sample isolation (mocked HTTP session)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from karma.models.yoob_asr import YoobASR
from karma.registries.model_registry import model_registry


def _response(status_code, payload=None, text=""):
    return SimpleNamespace(status_code=status_code, json=lambda: payload or {}, text=text)


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setenv("YOOB_API_KEY", "test-key")
    return YoobASR(model_name_or_path="yoob-asr-pro-v1", domain="medical")


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("YOOB_API_KEY", raising=False)
    with pytest.raises(ValueError):
        YoobASR()


def test_request_shape(model):
    model.session.post = MagicMock(return_value=_response(200, {"text": "Take ramipril daily."}))
    assert model.transcribe(b"RIFF....WAVE") == "Take ramipril daily."
    kwargs = model.session.post.call_args.kwargs
    assert kwargs["data"] == {"model": "yoob-asr-pro-v1", "response_format": "json", "domain": "medical"}
    assert model.session.headers["Authorization"] == "Bearer test-key"


def test_retries_rate_limit_then_succeeds(model):
    model.session.post = MagicMock(side_effect=[_response(429, text="rate limited"), _response(200, {"text": "ok"})])
    with patch("karma.utils.retry.time.sleep"):
        assert model.transcribe(b"audio") == "ok"
    assert model.session.post.call_count == 2


def test_failed_sample_is_isolated(model):
    model.session.post = MagicMock(side_effect=[_response(400, text="bad audio"), _response(200, {"text": "fine"})])
    out = model.run([SimpleNamespace(audio=b"a"), SimpleNamespace(audio=b"b")], max_workers=1)
    assert out[0]["text"] == "" and "400" in out[0]["error"]
    assert out[1] == {"text": "fine", "error": None}


def test_models_registered():
    for name in ("yoob-asr-pro-v1", "yoob-asr-pro-v1-medical", "yoob-asr-turbo-v1"):
        assert model_registry.get_model_meta(name).loader_class == "karma.models.yoob_asr.YoobASR"
