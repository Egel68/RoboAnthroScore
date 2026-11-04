"""Opt-in integration test for a running local rootless Podman VLM pod."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    os.environ.get("ROBO_PODMAN_INTEGRATION") != "1",
    reason="set ROBO_PODMAN_INTEGRATION=1 to run the local Podman/model smoke test",
)


def _run_wrapper(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "robo_anthro_score.podman_runtime", *arguments],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        timeout=600,
        check=False,
    )


def test_podman_analyze_uses_pod_and_persists_host_json(tmp_path):
    photo_value = os.environ.get("ROBO_PODMAN_TEST_PHOTO", "photos/robot_4.png")
    photo = Path(photo_value)
    if not photo.is_absolute():
        photo = PROJECT_ROOT / photo
    output_dir = tmp_path / "results"
    result_file = output_dir / "analysis.json"

    status_run = _run_wrapper("status")
    assert status_run.returncode == 0, status_run.stderr
    status = json.loads(status_run.stdout)
    assert status["state"] == "running"
    assert status["ready"] is True
    assert status["backend"] in {"cpu", "cuda"}
    assert status["ports_published"] is False

    analysis_run = _run_wrapper(
        "analyze",
        "--photo", str(photo),
        "--model-variant", "3b",
        "--language", "ru",
        "--regression-artifact", str(PROJECT_ROOT / "results/regression/primary-ridge-18.joblib"),
        "--output-dir", str(output_dir),
        "--output-name", result_file.name,
    )
    assert analysis_run.returncode == 0, analysis_run.stderr
    output = json.loads(analysis_run.stdout)
    saved = json.loads(result_file.read_text(encoding="utf-8"))

    assert output == saved
    assert len(output["criteria"]) == 18
    assert len(output["criterion_explanations"]) == 18
    assert len(output["shap"]["contributions"]) == 18
    assert output["model_metadata"]["vlm"]["backend"] == status["backend"]
    assert output["prediction"]["status"] == "exploratory"
    assert output["prediction"]["rubric_status"] == "provisional"
    assert output["assumptions"]["R_псих"]["kind"] == "parameter_assumption"
    assert "P_внедр(A)" not in output["prediction"]
