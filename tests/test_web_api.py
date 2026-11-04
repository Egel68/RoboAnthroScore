import json
from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from robo_anthro_score import photo_analysis
from robo_anthro_score.data import ROBOTS, TARGET_NAME
from robo_anthro_score.regression import REGRESSION_FEATURE_SETS, make_regression_pipeline
from robo_anthro_score.regression_artifacts import save_regression_model
from robo_anthro_score.vlm_client import VLMClientError, VLMResponse
from robo_anthro_score.vlm_rubric import CRITERIA
from robo_anthro_score.vlm_validation import ValidatedVLMResult, VLMResponseValidationError
from robo_anthro_score.web import backend as web_backend
from robo_anthro_score.web.backend import BackendSettings, create_app


def _training_frame():
    features = REGRESSION_FEATURE_SETS["criteria"]
    rows = []
    for group_index in range(16):
        for robot_index, robot in enumerate(ROBOTS):
            rows.append({
                "respondent_group": f"group_{group_index}",
                "robot": robot,
                TARGET_NAME: float((group_index * 7 + robot_index * 13) % 101),
                **{
                    feature: float((group_index * (index + 2) + robot_index) % 8)
                    for index, feature in enumerate(features)
                },
            })
    return pd.DataFrame(rows)


def _metrics():
    return {
        "expert_group": {"mae": 14.2, "r2": 0.61, "baseline_mae": 20.0, "baseline_r2": 0.3},
        "leave_one_robot_out": {"mae": 13.8, "r2": 0.62, "baseline_mae": 29.4, "baseline_r2": -0.1},
    }


def _criteria(score=3):
    return {
        criterion.code: {"score": score, "evidence": f"Виден признак {criterion.code}."}
        for criterion in CRITERIA
    }


def _validated():
    response = VLMResponse(
        content="{}", model="qwen2.5-vl-3b-instruct", language="ru",
        model_variant="3b", backend="cpu", fallback_reason=None,
    )
    return ValidatedVLMResult(criteria=_criteria(), response=response, attempts=1)


def _png_bytes(size=(8, 8), color="white"):
    buffer = BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def _artifact(tmp_path):
    model = make_regression_pipeline("ridge", seed=17)
    frame = _training_frame()
    model.fit(frame.loc[:, REGRESSION_FEATURE_SETS["criteria"]], frame[TARGET_NAME])
    path = tmp_path / "artifact.joblib"
    save_regression_model(model, path, seed=17, metrics=_metrics(), training_records=len(frame))
    return path


@pytest.fixture()
def artifact_path(tmp_path):
    return _artifact(tmp_path)


@pytest.fixture()
def client(monkeypatch, artifact_path):
    validated = _validated()
    monkeypatch.setattr(photo_analysis, "extract_validated", lambda *_args, **_kwargs: validated)
    app = create_app(
        BackendSettings(artifact_path=artifact_path, max_upload_bytes=20 * 1024 * 1024),
        vlm_client_factory=lambda: object(),
    )
    with TestClient(app) as test_client:
        yield test_client


def test_healthz_reports_ready_artifact(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "backend"
    assert body["artifact"]["model_version"] == "ridge-18-v1"
    assert body["artifact"]["validation_mae"] == 13.8


def test_healthz_fails_without_artifact_and_analysis_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(
        photo_analysis, "extract_validated",
        lambda *_args, **_kwargs: pytest.fail("VLM must not be called without an artifact"),
    )
    app = create_app(
        BackendSettings(artifact_path=tmp_path / "missing.joblib"),
        vlm_client_factory=lambda: object(),
    )
    with TestClient(app) as test_client:
        health = test_client.get("/healthz")
        assert health.status_code == 503
        assert health.json()["status"] == "error"
        analysis = test_client.post(
            "/api/v1/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        )
        assert analysis.status_code == 503
        assert "percentage" not in analysis.text


def test_healthz_fails_with_incompatible_metadata(tmp_path):
    artifact = _artifact(tmp_path)
    metadata_path = artifact.with_suffix(artifact.suffix + ".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["model_version"] = "other-model"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    app = create_app(BackendSettings(artifact_path=artifact), vlm_client_factory=lambda: object())
    with TestClient(app) as test_client:
        response = test_client.get("/healthz")
        assert response.status_code == 503
        assert "version" in response.json()["detail"].casefold()


def test_analyze_returns_full_existing_contract(client):
    response = client.post(
        "/api/v1/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == "robo-anthro-photo-analysis-v1"
    assert len(body["criteria"]) == 18
    assert len(body["criterion_explanations"]) == 18
    assert body["prediction"]["percentage"] is not None
    assert body["prediction"]["status"] == "exploratory"
    assert body["prediction"]["rubric_status"] == "provisional"


@pytest.mark.parametrize(
    "data,name,content_type,detail",
    [
        (b"", "empty.png", "image/png", "пуст"),
        (b"\x89PNG\r\n\x1a\nbroken", "broken.png", "image/png", "поврежд"),
        (b"plain text", "notes.txt", "text/plain", "PNG"),
    ],
)
def test_upload_rejects_invalid_content_before_vlm(
    client, monkeypatch, data, name, content_type, detail,
):
    monkeypatch.setattr(
        photo_analysis, "extract_validated",
        lambda *_args, **_kwargs: pytest.fail("invalid upload must not reach the VLM"),
    )
    response = client.post("/api/v1/analyze", files={"photo": (name, data, content_type)})
    assert response.status_code == 400
    assert detail.casefold() in response.json()["error"]["message"].casefold()


def test_upload_rejects_oversized_file_before_vlm(tmp_path, monkeypatch):
    artifact = _artifact(tmp_path)
    monkeypatch.setattr(
        photo_analysis, "extract_validated",
        lambda *_args, **_kwargs: pytest.fail("oversized upload must not reach the VLM"),
    )
    app = create_app(
        BackendSettings(artifact_path=artifact, max_upload_bytes=64),
        vlm_client_factory=lambda: object(),
    )
    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/v1/analyze", files={"photo": ("robot.png", _png_bytes((64, 64)), "image/png")},
        )
    assert response.status_code == 413
    assert "размер" in response.json()["error"]["message"]


def test_temporary_photo_is_removed_after_success_and_failure(
    artifact_path, monkeypatch, tmp_path,
):
    monkeypatch.setattr(web_backend.tempfile, "gettempdir", lambda: str(tmp_path))
    app = create_app(
        BackendSettings(artifact_path=artifact_path),
        vlm_client_factory=lambda: object(),
    )
    validated = _validated()
    monkeypatch.setattr(photo_analysis, "extract_validated", lambda *_args, **_kwargs: validated)
    with TestClient(app) as test_client:
        assert test_client.post(
            "/api/v1/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        ).status_code == 200
        assert list(tmp_path.glob(web_backend.TEMP_PREFIX + "*")) == []

        def fail(*_args, **_kwargs):
            raise VLMClientError("local VLM refused")

        monkeypatch.setattr(photo_analysis, "extract_validated", fail)
        assert test_client.post(
            "/api/v1/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        ).status_code == 502
        assert list(tmp_path.glob(web_backend.TEMP_PREFIX + "*")) == []


def test_busy_refusal_does_not_start_a_second_vlm_call(client, monkeypatch):
    monkeypatch.setattr(
        photo_analysis, "extract_validated",
        lambda *_args, **_kwargs: pytest.fail("busy request must not call the VLM"),
    )
    lock = client.app.state.analysis_lock
    assert lock.acquire(blocking=False)
    try:
        response = client.post(
            "/api/v1/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        )
    finally:
        lock.release()
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "busy"
    assert "percentage" not in response.text


@pytest.mark.parametrize(
    "error,status,code",
    [
        (VLMClientError("offline"), 502, "vlm_unavailable"),
        (VLMResponseValidationError("bad json"), 502, "invalid_vlm_response"),
    ],
)
def test_analysis_errors_have_no_partial_percentage(
    artifact_path, monkeypatch, error, status, code,
):
    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(photo_analysis, "extract_validated", fail)
    app = create_app(
        BackendSettings(artifact_path=artifact_path),
        vlm_client_factory=lambda: object(),
    )
    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/v1/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        )
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "percentage" not in response.text


def test_too_many_missing_scores_is_an_error_without_percentage(artifact_path, monkeypatch):
    validated = _validated()
    validated.criteria[CRITERIA[0].code]["score"] = None
    monkeypatch.setattr(photo_analysis, "extract_validated", lambda *_args, **_kwargs: validated)
    app = create_app(
        BackendSettings(artifact_path=artifact_path, max_missing=0),
        vlm_client_factory=lambda: object(),
    )
    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/v1/analyze", files={"photo": ("robot.png", _png_bytes(), "image/png")},
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "too_many_missing"
    assert "percentage" not in response.text