import base64
import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from robo_anthro_score.vlm_client import VLMClient
from robo_anthro_score.vlm_rubric import CRITERION_CODES, RUBRIC_STATUS, RUBRIC_VERSION
from robo_anthro_score.vlm_validation import extract_validated


def _png_bytes():
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    pixel = zlib.compress(b"\0\xff\xff\xff")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixel) + chunk(b"IEND", b"")


@pytest.fixture
def fake_server():
    received = {"paths": [], "payloads": []}
    content = json.dumps({
        code: {"score": index % 8, "evidence": f"Visible design cue for {code}."}
        for index, code in enumerate(CRITERION_CODES)
    })
    received["content"] = content

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["paths"].append(self.path)
            length = int(self.headers["Content-Length"])
            received["payloads"].append(json.loads(self.rfile.read(length).decode("utf-8")))
            body = json.dumps({
                "model": "fake-vlm",
                "choices": [{"message": {"content": content}}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(("language", "expected_language"), [("ru", "Russian"), ("en", "English")])
@pytest.mark.parametrize(
    ("model_variant", "expected_model", "backend", "fallback_reason"),
    [
        ("3b", "qwen2.5-vl-3b-instruct", "cuda", None),
        ("7b", "qwen2.5-vl-7b-instruct", "cpu", "CUDA probe failed: device unavailable"),
    ],
)
def test_client_sends_image_rubric_language_and_strict_nested_schema(
    tmp_path, fake_server, language, expected_language,
    model_variant, expected_model, backend, fallback_reason,
):
    endpoint, received = fake_server
    photo = tmp_path / "robot.png"
    original_image = _png_bytes()
    photo.write_bytes(original_image)

    result = VLMClient(
        endpoint=endpoint,
        seed=37,
        model_variant=model_variant,
        backend=backend,
        device="CUDA0" if backend == "cuda" else None,
        fallback_reason=fallback_reason,
    ).extract(photo, language=language)

    assert received["paths"] == ["/v1/chat/completions"]
    payload = received["payloads"][0]
    assert payload["model"] == expected_model
    assert payload["temperature"] == 0
    assert payload["seed"] == 37
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"] is True

    messages = payload["messages"]
    assert messages[0]["role"] == "system"
    assert expected_language in messages[0]["content"]
    assert "provisional" in messages[0]["content"]
    assert "visible" in messages[0]["content"].casefold()
    assert ("Cyrillic script only" if language == "ru" else "Latin script only") in messages[0]["content"]
    prompt = messages[1]["content"][0]["text"]
    assert "P01" in prompt and "D02" in prompt and "E05" in prompt
    if language == "ru":
        assert "7 = Плечи, торс и таз" in prompt
    else:
        assert "7 = Shoulders, torso, and pelvis" in prompt
        assert "Плечи" not in prompt
    assert RUBRIC_VERSION in prompt

    image_url = messages[1]["content"][1]["image_url"]["url"]
    prefix, encoded_image = image_url.split(",", maxsplit=1)
    assert prefix == "data:image/png;base64"
    assert base64.b64decode(encoded_image) == original_image

    schema = payload["response_format"]["json_schema"]["schema"]
    assert tuple(schema["properties"]) == CRITERION_CODES
    assert tuple(schema["required"]) == CRITERION_CODES
    assert schema["additionalProperties"] is False
    for criterion in CRITERION_CODES:
        item_schema = schema["properties"][criterion]
        assert set(item_schema["properties"]) == {"score", "evidence"}
        assert item_schema["properties"]["score"]["anyOf"] == [
            {"type": "integer", "minimum": 0, "maximum": 7},
            {"type": "null"},
        ]
        assert item_schema["properties"]["evidence"]["minLength"] == 1
        assert item_schema["additionalProperties"] is False

    assert result.content == received["content"]
    assert set(json.loads(result.content)) == set(CRITERION_CODES)
    assert result.language == language
    expected_metadata = {
        "model": expected_model,
        "server_model": "fake-vlm",
        "model_variant": model_variant,
        "quantization": "Q4_K_M",
        "mmproj_quantization": "Q8_0",
        "backend": backend,
        "language": language,
        "rubric_version": RUBRIC_VERSION,
        "rubric_status": RUBRIC_STATUS,
    }
    if backend == "cuda":
        expected_metadata["device"] = "CUDA0"
    if fallback_reason:
        expected_metadata["fallback_reason"] = fallback_reason
    assert result.metadata() == expected_metadata


def test_repeated_client_requests_keep_fixed_settings_and_identical_scores_and_evidence(
    tmp_path, fake_server
):
    endpoint, received = fake_server
    photo = tmp_path / "same-robot.png"
    photo.write_bytes(_png_bytes())
    client = VLMClient(endpoint=endpoint, seed=41)

    first = extract_validated(client, photo, language="en")
    second = extract_validated(client, photo, language="en")

    assert first.criteria == second.criteria
    assert first.response.content == second.response.content
    assert first.metadata()["rubric_status"] == "provisional"
    assert first.metadata()["model_variant"] == "3b"
    assert first.metadata()["backend"] == "cpu"
    assert len(received["payloads"]) == 2
    assert received["payloads"][0] == received["payloads"][1]
    request = received["payloads"][0]
    assert request["model"] == "qwen2.5-vl-3b-instruct"
    assert request["temperature"] == 0
    assert request["seed"] == 41
    assert "English" in request["messages"][0]["content"]


def test_model_variant_and_actual_backend_are_validated():
    with pytest.raises(ValueError, match="model_variant"):
        VLMClient(model_variant="14b")
    with pytest.raises(ValueError, match="actual runtime backend"):
        VLMClient(backend="auto")
    with pytest.raises(ValueError, match="only when the actual backend is CPU"):
        VLMClient(backend="cuda", fallback_reason="GPU is unavailable")
    with pytest.raises(ValueError, match="device metadata"):
        VLMClient(backend="cpu", device="CUDA0")
    with pytest.raises(ValueError, match="device metadata"):
        VLMClient(backend="cuda", device="gpu0")


def test_client_refuses_non_loopback_endpoint():
    with pytest.raises(ValueError, match="loopback"):
        VLMClient(endpoint="https://example.com")
