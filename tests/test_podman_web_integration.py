"""Opt-in real-Podman smoke for the three-service web pod.

Run only on a host with rootless Podman, built images, local weights and a
compatible regression artifact:

    ROBO_PODMAN_WEB_INTEGRATION=1 uv run pytest tests/test_podman_web_integration.py
"""
import json
import os
import shutil
import subprocess
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image

from robo_anthro_score.podman_runtime import (
    DEFAULT_MODEL_DIR,
    DEFAULT_REGRESSION_ARTIFACT,
    DEFAULT_WEB_HOST_PORT,
    get_model_profile,
)

ENABLED = os.environ.get("ROBO_PODMAN_WEB_INTEGRATION") == "1"
PROFILE = get_model_profile("3b")
MODELS_PRESENT = all(
    (DEFAULT_MODEL_DIR / name).is_file()
    for name in (PROFILE.model_filename, PROFILE.mmproj_filename)
)
ARTIFACT_PRESENT = (
    DEFAULT_REGRESSION_ARTIFACT.is_file()
    and DEFAULT_REGRESSION_ARTIFACT.with_suffix(DEFAULT_REGRESSION_ARTIFACT.suffix + ".json").is_file()
)

pytestmark = pytest.mark.skipif(
    not (ENABLED and shutil.which("podman") and MODELS_PRESENT and ARTIFACT_PRESENT),
    reason="set ROBO_PODMAN_WEB_INTEGRATION=1 with Podman, local 3B weights and a regression artifact",
)


def _run_podman(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["podman", *arguments], capture_output=True, text=True, check=False, timeout=120,
    )


def _cli(*arguments: str, timeout: int = 900) -> dict:
    result = subprocess.run(
        ["uv", "run", "robo-vlm-podman", *arguments],
        capture_output=True, text=True, check=False, timeout=timeout,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads(result.stdout)


def _photo_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (64, 64), color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_web_pod_runs_three_services_and_analyzes_a_photo():
    started = _cli("web", "start", "--host-port", str(DEFAULT_WEB_HOST_PORT))
    try:
        assert started["ready"] is True
        assert started["ports_published"] == {
            "ui": f"127.0.0.1:{DEFAULT_WEB_HOST_PORT}", "backend": None, "vlm": None,
        }
        containers = _run_podman("ps", "--format", "json", "--filter", "pod=robo-anthro-web")
        assert containers.returncode == 0, containers.stderr
        names = {item["Names"][0] for item in json.loads(containers.stdout or "[]")}
        assert names == {"robo-anthro-web-vlm", "robo-anthro-web-backend", "robo-anthro-web-ui"}

        pod_info = json.loads(_run_podman("pod", "inspect", "robo-anthro-web").stdout)[0]
        published = [
            binding
            for container in pod_info.get("Containers", [])
            for binding in (container.get("Ports") or [])
            if binding.get("HostPort")
        ]
        assert [binding["HostPort"] for binding in published] == [str(DEFAULT_WEB_HOST_PORT)]

        status = _cli("web", "status")
        assert status["ready"] is True
        assert all(service["ready"] for service in status["services"].values())

        with httpx.Client(timeout=600) as client:
            page = client.get(f"http://127.0.0.1:{DEFAULT_WEB_HOST_PORT}/")
            assert page.status_code == 200
            result = client.post(
                f"http://127.0.0.1:{DEFAULT_WEB_HOST_PORT}/api/analyze",
                files={"photo": ("robot.png", _photo_bytes(), "image/png")},
            )
        assert result.status_code == 200, result.text[-2000:]
        body = result.json()
        assert body["schema_version"] == "robo-anthro-photo-analysis-v1"
        assert len(body["criterion_explanations"]) == 18
        assert body["prediction"]["percentage"] is not None

        leftovers = _run_podman(
            "exec", "robo-anthro-web-backend", "python", "-c",
            "import glob, tempfile; print(glob.glob(tempfile.gettempdir() + '/robo-web-upload-*'))",
        )
        assert leftovers.returncode == 0
        assert leftovers.stdout.strip() == "[]"
    finally:
        _cli("web", "stop")
