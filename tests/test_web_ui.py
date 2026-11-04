from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from robo_anthro_score.vlm_rubric import CRITERIA
from robo_anthro_score.web import ui as web_ui
from robo_anthro_score.web.ui import UISettings, create_ui_app


def _png_bytes(size=(8, 8)):
    buffer = BytesIO()
    Image.new("RGB", size, color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def _result_payload():
    missing_code = CRITERIA[0].code
    explanations = []
    criteria = {}
    for index, criterion in enumerate(CRITERIA):
        score = None if criterion.code == missing_code else 3
        criteria[criterion.code] = {"score": score, "evidence": f"Основание для {criterion.code}."}
        explanations.append({
            "code": criterion.code,
            "score": score,
            "evidence": f"Основание для {criterion.code}.",
            "shap_contribution": round(1.25 * ((index % 3) - 1), 2),
            "shap_unit": "percentage_points",
        })
    return {
        "schema_version": "robo-anthro-photo-analysis-v1",
        "criteria": criteria,
        "criterion_explanations": explanations,
        "prediction": {
            "percentage": 63.4,
            "expected_error": {"validation_scheme": "leave_one_robot_out", "mae": 13.8, "r2": 0.62},
            "expert_group_validation": {"mae": 14.2, "r2": 0.61},
            "missing_count": 1,
            "missing_criteria": [missing_code],
            "reliability_status": "ok",
            "status": "exploratory",
            "rubric_status": "provisional",
            "clamped": False,
        },
        "model_metadata": {
            "vlm": {"model": "qwen2.5-vl-3b-instruct", "language": "ru", "attempts": 1},
        },
    }


def _client(monkeypatch, *, allowed_hosts=("testserver",), **overrides):
    app = create_ui_app(UISettings(allowed_hosts=allowed_hosts, **overrides))
    return TestClient(app)


def test_ui_page_has_single_image_input_preview_and_waiting_state(monkeypatch):
    with _client(monkeypatch) as client:
        response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert 'accept="image/png,image/jpeg"' in html
    assert 'name="photo"' in html
    assert 'id="preview"' in html
    assert 'id="waiting"' in html
    assert "Изображение обрабатывается локально" in html


def test_ui_script_blocks_repeated_submission_and_clears_previous_result(monkeypatch):
    with _client(monkeypatch) as client:
        response = client.get("/static/app.js")
    assert response.status_code == 200
    script = response.text
    assert "if (busy) { return; }" in script
    assert "button.disabled = true" in script
    assert 'resultBox.innerHTML = ""' in script
    assert "waiting.hidden = false" in script


def test_render_shows_warnings_null_scores_and_contributions(monkeypatch):
    payload = _result_payload()
    monkeypatch.setattr(
        web_ui, "_proxy_to_backend",
        lambda *_args, **_kwargs: (200, payload, None),
    )
    with _client(monkeypatch) as client:
        response = client.post(
            "/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        )
    assert response.status_code == 200
    html = response.text
    assert "63.4" in html
    assert "exploratory" in html
    assert "provisional" in html
    assert "Ожидаемая MAE" in html
    assert "R²" in html
    assert html.count('<td class="code">') == 18
    assert '<td class="score null">нет оценки</td>' in html
    assert "Вклад, п.п." in html
    assert "+1.25" in html
    assert "не доказывают причинность" in html


def test_error_page_contains_no_percentage_and_no_previous_result(monkeypatch):
    monkeypatch.setattr(
        web_ui, "_proxy_to_backend",
        lambda *_args, **_kwargs: (502, None, "Локальная VLM недоступна."),
    )
    with _client(monkeypatch) as client:
        response = client.post(
            "/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        )
    assert response.status_code == 502
    assert "Локальная VLM недоступна" in response.text
    assert "percentage" not in response.text
    assert "63.4" not in response.text


def test_api_proxy_maps_busy_and_timeout_without_leaking_details(monkeypatch):
    monkeypatch.setattr(
        web_ui, "_proxy_to_backend",
        lambda *_args, **_kwargs: (409, {"error": {"message": "Уже выполняется другой анализ."}}, "Уже выполняется другой анализ."),
    )
    with _client(monkeypatch) as client:
        busy = client.post(
            "/api/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        )
    assert busy.status_code == 409
    assert busy.json()["error"]["message"] == "Уже выполняется другой анализ."

    monkeypatch.setattr(
        web_ui, "_proxy_to_backend",
        lambda *_args, **_kwargs: (504, None, "Истекло время ожидания анализа."),
    )
    with _client(monkeypatch) as client:
        timeout = client.post(
            "/api/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        )
    assert timeout.status_code == 504
    assert "Истекло время" in timeout.json()["error"]["message"]
    assert "httpx" not in timeout.text


def test_same_origin_host_and_origin_are_enforced(monkeypatch):
    calls = []
    monkeypatch.setattr(
        web_ui, "_proxy_to_backend",
        lambda *args, **kwargs: calls.append(args) or (200, _result_payload(), None),
    )
    with _client(monkeypatch, allowed_hosts=("127.0.0.1:8080",)) as client:
        wrong_host = client.post(
            "/api/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        )
    assert wrong_host.status_code == 403
    assert calls == []

    with _client(monkeypatch) as client:
        wrong_origin = client.post(
            "/api/analyze",
            files={"photo": ("robot.png", _png_bytes(), "image/png")},
            headers={"origin": "http://evil.example"},
        )
        same_origin = client.post(
            "/api/analyze",
            files={"photo": ("robot.png", _png_bytes(), "image/png")},
            headers={"origin": "http://testserver"},
        )
    assert wrong_origin.status_code == 403
    assert same_origin.status_code == 200
    assert "access-control-allow-origin" not in same_origin.headers


def test_ui_rejects_oversized_upload_before_proxy(monkeypatch):
    monkeypatch.setattr(
        web_ui, "_proxy_to_backend",
        lambda *_args, **_kwargs: pytest.fail("oversized upload must not reach the backend proxy"),
    )
    with _client(monkeypatch, max_upload_bytes=32) as client:
        response = client.post(
            "/api/analyze", files={"photo": ("robot.png", _png_bytes((64, 64)), "image/png")},
        )
    assert response.status_code == 413


def test_ui_healthz_reports_ready(monkeypatch):
    with _client(monkeypatch) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "ui"}
