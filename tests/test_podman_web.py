import subprocess

import pytest

from robo_anthro_score import podman_runtime as runtime
from robo_anthro_score.podman_runtime import GPUProbe, PodmanRuntimeError, build_parser, get_model_profile


def _prepare_assets(tmp_path):
    profile = get_model_profile("3b")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    for filename in (profile.model_filename, profile.mmproj_filename):
        (model_dir / filename).write_bytes(b"local weight")
    artifact = tmp_path / "regression.joblib"
    artifact.write_bytes(b"trusted artifact")
    artifact.with_suffix(".joblib.json").write_text("{}", encoding="utf-8")
    return model_dir, artifact


def _args(tmp_path, *extra):
    model_dir, artifact = _prepare_assets(tmp_path)
    return build_parser().parse_args([
        "web", "start", "--models-dir", str(model_dir),
        "--regression-artifact", str(artifact), *extra,
    ])


def _mock_start(monkeypatch, *, health=True, cpu=True):
    record = {"pods": [], "runs": [], "health": [], "removed": []}
    monkeypatch.setattr(runtime, "_exists", lambda kind, _name: kind == "image")
    monkeypatch.setattr(runtime, "probe_cuda", lambda _image: GPUProbe(
        available=False, reason="test GPU unavailable",
    ))
    monkeypatch.setattr(runtime, "_check_cpu_memory", lambda _profile: (
        cpu, "20% RAM reserve verified" if cpu else "20% reserve would not remain",
    ))
    monkeypatch.setattr(
        runtime, "_create_pod",
        lambda pod, publish=(): record["pods"].append((pod, publish)),
    )
    monkeypatch.setattr(runtime, "_remove_pod", lambda pod: record["removed"].append(pod))

    def fake_launch(*launch_args, **_kwargs):
        record["vlm"] = launch_args
        return True, "vlm ready"

    monkeypatch.setattr(runtime, "_launch_vlm", fake_launch)

    def fake_health(container, port, path, timeout):
        record["health"].append((container, port, path))
        return health, "ready" if health else "not ready"

    monkeypatch.setattr(runtime, "_wait_for_http_health", fake_health)

    def fake_run(command):
        record["runs"].append(command)
        return subprocess.CompletedProcess(command, 0, "ok")

    monkeypatch.setattr(runtime, "_run", fake_run)
    return record


def test_web_start_launches_three_services_and_publishes_only_ui(tmp_path, monkeypatch):
    args = _args(tmp_path, "--host-port", "8099")
    record = _mock_start(monkeypatch)

    result = runtime.web_start(args)

    assert record["pods"] == [
        ("robo-anthro-web", ("127.0.0.1:8099:8080",)),
    ]
    assert record["vlm"][0:3] == (
        "robo-anthro-web", "robo-anthro-web-vlm", runtime.DEFAULT_VLM_IMAGE,
    )
    backend_command, ui_command = record["runs"]
    assert backend_command[backend_command.index("--entrypoint") + 1] == "robo-anthro-web-api"
    assert "-p" not in backend_command and "--publish" not in backend_command
    assert any(":/artifact:ro" in item for item in backend_command)
    assert any(item.startswith("ROBO_REGRESSION_ARTIFACT=/artifact/") for item in backend_command)
    assert "ROBO_VLM_ENDPOINT=http://127.0.0.1:9931" in backend_command

    assert ui_command[ui_command.index("--entrypoint") + 1] == "robo-anthro-web-ui"
    assert "--publish" not in ui_command and "-p" not in ui_command
    assert "ROBO_BACKEND_URL=http://127.0.0.1:8001" in ui_command
    assert not any(value == "--publish" for value in backend_command)

    assert record["health"] == [
        ("robo-anthro-web-backend", 8001, "/healthz"),
        ("robo-anthro-web-ui", 8080, "/healthz"),
    ]
    assert result["ready"] is True
    assert result["ui_url"] == "http://127.0.0.1:8099/"
    assert result["ports_published"] == {
        "ui": "127.0.0.1:8099", "backend": None, "vlm": None,
    }
    assert result["backend"] == "cpu"
    assert record["removed"] == []


def test_web_start_removes_partial_pod_when_backend_is_not_ready(tmp_path, monkeypatch):
    args = _args(tmp_path)
    record = _mock_start(monkeypatch, health=False)

    with pytest.raises(PodmanRuntimeError, match="backend is not ready"):
        runtime.web_start(args)

    assert record["removed"] == ["robo-anthro-web"]
    assert len(record["runs"]) == 1


def test_web_start_requires_images_weights_and_artifact(tmp_path, monkeypatch):
    args = _args(tmp_path)
    monkeypatch.setattr(runtime, "_exists", lambda _kind, _name: False)
    with pytest.raises(PodmanRuntimeError, match="application image"):
        runtime.web_start(args)

    monkeypatch.setattr(runtime, "_exists", lambda kind, _name: kind == "image")
    empty_models = tmp_path / "empty-models"
    empty_models.mkdir()
    missing_weights = build_parser().parse_args([
        "web", "start", "--models-dir", str(empty_models),
        "--regression-artifact", str(tmp_path / "missing.joblib"),
    ])
    with pytest.raises(PodmanRuntimeError, match="variant 3b is not installed"):
        runtime.web_start(missing_weights)

    _mock_start(monkeypatch)
    missing_artifact = build_parser().parse_args([
        "web", "start", "--models-dir", str(tmp_path / "models"),
        "--regression-artifact", str(tmp_path / "missing.joblib"),
    ])
    with pytest.raises(PodmanRuntimeError, match="artifact or metadata is missing"):
        runtime.web_start(missing_artifact)


def test_web_start_refuses_when_cli_vlm_pod_is_running(tmp_path, monkeypatch):
    args = _args(tmp_path)
    monkeypatch.setattr(
        runtime, "_exists",
        lambda kind, name: kind == "image" or (kind == "pod" and name == "robo-anthro-vlm"),
    )
    with pytest.raises(PodmanRuntimeError, match="stop it before starting the web pod"):
        runtime.web_start(args)


def test_web_status_requires_all_three_services(tmp_path, monkeypatch):
    args = build_parser().parse_args(["web", "status"])
    monkeypatch.setattr(runtime, "_exists", lambda *_args: True)
    monkeypatch.setattr(runtime, "_inspect_pod", lambda _pod: {"Labels": {
        runtime.MANAGED_POD_LABEL: runtime.MANAGED_POD_VALUE,
    }})
    monkeypatch.setattr(runtime, "_inspect_container", lambda _name: {"State": {"Running": True}})
    monkeypatch.setattr(runtime, "_container_running", lambda _info: True)
    monkeypatch.setattr(runtime, "_wait_for_health", lambda *_args: (True, "vlm ready"))

    healthy = {"value": True}
    monkeypatch.setattr(runtime, "_wait_for_http_health", lambda *_args: (
        healthy["value"], "ready" if healthy["value"] else "not ready",
    ))
    ready = runtime.web_status(args)
    assert ready["ready"] is True
    assert ready["state"] == "running"
    assert set(ready["services"]) == {"vlm", "backend", "ui"}
    assert ready["ports_published"] == {
        "ui": "127.0.0.1:8080", "backend": None, "vlm": None,
    }

    healthy["value"] = False
    degraded = runtime.web_status(args)
    assert degraded["ready"] is False
    assert degraded["state"] == "degraded"
    assert degraded["services"]["vlm"]["ready"] is True
    assert degraded["services"]["backend"]["ready"] is False


def test_web_status_reports_stopped_and_unmanaged(monkeypatch):
    args = build_parser().parse_args(["web", "status"])
    monkeypatch.setattr(runtime, "_exists", lambda *_args: False)
    assert runtime.web_status(args)["state"] == "stopped"

    monkeypatch.setattr(runtime, "_exists", lambda *_args: True)
    monkeypatch.setattr(runtime, "_inspect_pod", lambda _pod: {"Labels": {}})
    assert runtime.web_status(args)["state"] == "unmanaged"


def test_web_stop_removes_only_the_managed_web_pod(monkeypatch):
    args = build_parser().parse_args(["web", "stop"])
    commands = []
    monkeypatch.setattr(runtime, "_exists", lambda *_args: True)
    monkeypatch.setattr(runtime, "_inspect_pod", lambda _pod: {"Labels": {
        runtime.MANAGED_POD_LABEL: runtime.MANAGED_POD_VALUE,
    }})
    monkeypatch.setattr(runtime, "_run", lambda command: (
        commands.append(command) or subprocess.CompletedProcess(command, 0, "removed")
    ))

    result = runtime.web_stop(args)

    assert commands == [["pod", "rm", "--force", "robo-anthro-web"]]
    assert result["local_files_preserved"] is True


def test_web_stop_refuses_unmanaged_pod(monkeypatch):
    args = build_parser().parse_args(["web", "stop"])
    monkeypatch.setattr(runtime, "_exists", lambda *_args: True)
    monkeypatch.setattr(runtime, "_inspect_pod", lambda _pod: {"Labels": {}})
    monkeypatch.setattr(runtime, "_run", lambda *_args: pytest.fail("unmanaged pod must not be removed"))
    with pytest.raises(PodmanRuntimeError, match="not managed by robo-anthro-score"):
        runtime.web_stop(args)


def test_web_parser_defaults_and_health_probe_command(monkeypatch):
    parser = build_parser()
    start = parser.parse_args(["web", "start"])
    assert start.web_command == "start"
    assert start.host_port == 8080
    assert start.web_pod_name == "robo-anthro-web"
    assert start.model_variant == "3b"
    assert parser.parse_args(["web", "status"]).web_command == "status"
    assert parser.parse_args(["web", "stop"]).web_command == "stop"

    commands = []
    monkeypatch.setattr(runtime, "_inspect_container", lambda _name: {"State": {"Running": True}})
    monkeypatch.setattr(runtime, "_container_running", lambda _info: True)
    monkeypatch.setattr(runtime, "_run", lambda command: (
        commands.append(command) or subprocess.CompletedProcess(command, 0, "ok")
    ))
    ready, _detail = runtime._wait_for_http_health("web-ui", 8080, "/healthz", 1)
    assert ready is True
    assert commands[0][0:2] == ["exec", "web-ui"]
    assert "urllib.request.urlopen" in commands[0][-1]
