import pytest

from robo_anthro_score.vlm_client import VLMClient
from robo_anthro_score.vlm_input import VLMInputError


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("robot.txt", b"not an image", "Unsupported image format"),
        ("robot.png", b"", "Image file is empty"),
        ("robot.png", b"\x89PNG\r\n\x1a\n", "invalid or damaged"),
    ],
)
def test_invalid_image_is_rejected_before_http_call(tmp_path, monkeypatch, filename, content, message):
    photo = tmp_path / filename
    photo.write_bytes(content)
    calls = []

    def unexpected_http_call(*_args, **_kwargs):
        calls.append(True)
        raise AssertionError("HTTP request must not be made for invalid image input")

    monkeypatch.setattr("robo_anthro_score.vlm_client.urlopen", unexpected_http_call)
    with pytest.raises(VLMInputError, match=message):
        VLMClient().extract(photo)
    assert calls == []


def test_missing_image_is_rejected_before_http_call(tmp_path, monkeypatch):
    calls = []

    def unexpected_http_call(*_args, **_kwargs):
        calls.append(True)
        raise AssertionError("HTTP request must not be made for a missing image")

    monkeypatch.setattr("robo_anthro_score.vlm_client.urlopen", unexpected_http_call)
    with pytest.raises(VLMInputError, match="does not exist"):
        VLMClient().extract(tmp_path / "missing.png")
    assert calls == []
