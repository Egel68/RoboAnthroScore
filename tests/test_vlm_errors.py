import io

import pytest
from urllib.error import HTTPError, URLError

from robo_anthro_score.vlm_client import (
    VLMClient,
    VLMResponse,
    VLMUnavailableError,
    VLMMemoryError,
)
from robo_anthro_score.vlm_validation import extract_validated


def _mock_image_validation(monkeypatch):
    monkeypatch.setattr(
        "robo_anthro_score.vlm_client.read_supported_image",
        lambda _path: (b"validated-image", "image/png"),
    )


def test_unavailable_endpoint_has_actionable_error(monkeypatch):
    _mock_image_validation(monkeypatch)

    def unavailable(*_args, **_kwargs):
        raise URLError("connection refused")

    monkeypatch.setattr("robo_anthro_score.vlm_client.urlopen", unavailable)
    with pytest.raises(VLMUnavailableError, match="unavailable or timed out") as exc_info:
        VLMClient().extract("robot.png")
    assert "health check" in str(exc_info.value)
    assert "no analysis result was produced" in str(exc_info.value)


def test_http_503_is_reported_as_vlm_unavailable(monkeypatch):
    _mock_image_validation(monkeypatch)
    error = HTTPError(
        "http://127.0.0.1:9931/v1/chat/completions",
        503,
        "Service Unavailable",
        hdrs=None,
        fp=io.BytesIO(b"model is loading"),
    )
    monkeypatch.setattr("robo_anthro_score.vlm_client.urlopen", lambda *_args, **_kwargs: (_ for _ in ()).throw(error))

    with pytest.raises(VLMUnavailableError, match="HTTP 503"):
        VLMClient().extract("robot.png")


def test_memory_error_reports_allocation_available_memory_and_fallback(monkeypatch):
    _mock_image_validation(monkeypatch)
    monkeypatch.setattr(
        "robo_anthro_score.vlm_client._available_memory_description",
        lambda: "available memory: 0.25 GiB",
    )
    error = HTTPError(
        "http://127.0.0.1:9931/v1/chat/completions",
        500,
        "Internal Server Error",
        hdrs=None,
        fp=io.BytesIO(b"GGML failed to allocate 1073741824 bytes; out of memory"),
    )
    monkeypatch.setattr("robo_anthro_score.vlm_client.urlopen", lambda *_args, **_kwargs: (_ for _ in ()).throw(error))

    with pytest.raises(VLMMemoryError) as exc_info:
        VLMClient().extract("robot.png")
    message = str(exc_info.value)
    assert "server-reported allocation: 1.00 GiB" in message
    assert "available memory: 0.25 GiB" in message
    assert "smaller model or quantization" in message
    assert "No analysis result was produced" in message


class _InvalidThenFailure:
    def __init__(self, error):
        self.calls = 0
        self.error = error

    def extract(self, _photo_path, language="ru", retry_feedback=False):
        self.calls += 1
        if self.calls == 1:
            return VLMResponse(content="{}", model="fake-vlm", language=language)
        assert retry_feedback is True
        raise self.error


@pytest.mark.parametrize("error_type", [VLMUnavailableError, VLMMemoryError])
def test_service_failure_during_retry_returns_no_partial_criteria(error_type):
    client = _InvalidThenFailure(error_type("VLM failure during retry; no result"))

    with pytest.raises(error_type, match="failure during retry"):
        extract_validated(client, "robot.png", language="en", max_attempts=3)

    assert client.calls == 2
