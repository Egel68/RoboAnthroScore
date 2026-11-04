import json
import subprocess

import pytest

from robo_anthro_score import podman_runtime as runtime
from robo_anthro_score.podman_runtime import (
    GPUProbe,
    MemoryBudget,
    PodmanRuntimeError,
    _check_cpu_memory,
    _has_cuda_offload,
    _model_files,
    _server_command,
    build_parser,
    get_model_profile,
    start_service,
)


def test_model_files_are_variant_specific_and_never_substituted(tmp_path):
    profile = get_model_profile("7b")
    with pytest.raises(PodmanRuntimeError, match="no model is downloaded or substituted"):
        _model_files(tmp_path, profile)

    (tmp_path / profile.model_filename).write_bytes(b"model")
    with pytest.raises(PodmanRuntimeError, match="mmproj-Qwen2.5-VL-7B"):
        _model_files(tmp_path, profile)


def test_start_missing_7b_fails_before_podman_or_download(tmp_path, monkeypatch):
    args = build_parser().parse_args([
        "start", "--model-variant", "7b", "--models-dir", str(tmp_path),
    ])

    def unexpected_podman(*_args, **_kwargs):
        raise AssertionError("missing local 7B files must fail before Podman is invoked")

    monkeypatch.setattr("robo_anthro_score.podman_runtime._exists", unexpected_podman)
    with pytest.raises(PodmanRuntimeError, match="variant 7b is not installed"):
        start_service(args)


def test_cpu_fallback_requires_20_percent_system_memory_reserve(monkeypatch):
    profile = get_model_profile("3b")
    monkeypatch.setattr(
        "robo_anthro_score.podman_runtime.system_memory_budget",
        lambda: MemoryBudget(total_mib=10_000, available_mib=5_000, source="test cgroup"),
    )
    allowed, detail = _check_cpu_memory(profile)
    assert not allowed
    assert "20%" not in detail
    assert "reserve would not remain" in detail

    monkeypatch.setattr(
        "robo_anthro_score.podman_runtime.system_memory_budget",
        lambda: MemoryBudget(total_mib=10_000, available_mib=6_000, source="test cgroup"),
    )
    allowed, detail = _check_cpu_memory(profile)
    assert allowed
    assert "CPU memory budget verified" in detail


def test_gpu_fit_target_and_cpu_arguments_are_explicit():
    profile = get_model_profile("3b")
    cuda_command = _server_command(profile, "cuda", 1229)
    assert cuda_command[-4:] == ["--fit", "on", "--fit-target", "1229"]
    assert cuda_command[cuda_command.index("--device") + 1] == "CUDA0"
    assert cuda_command[cuda_command.index("--n-gpu-layers") + 1] == "auto"
    assert cuda_command[cuda_command.index("--ctx-size") + 1] == "8192"
    assert cuda_command[cuda_command.index("--parallel") + 1] == "1"
    assert cuda_command[cuda_command.index("--image-min-tokens") + 1] == "1024"
    assert _server_command(profile, "cpu", None)[-6:] == [
        "--device", "none", "--n-gpu-layers", "0", "--fit", "off",
    ]


def test_cuda_offload_detection_requires_nonzero_layers():
    assert _has_cuda_offload("llama_model_load: offloaded 20/25 layers to GPU")
    assert not _has_cuda_offload("llama_model_load: offloaded 0/25 layers to GPU")
    assert not _has_cuda_offload("CUDA0: NVIDIA GeForce")


def test_cuda_probe_records_the_llama_device_id(monkeypatch):
    monkeypatch.setattr(runtime, "_gpu_passthrough_args", lambda: ("--device=/dev/dxg",))
    monkeypatch.setattr(runtime, "_run", lambda command: subprocess.CompletedProcess(
        command, 0, "Available devices:\n  CUDA0: NVIDIA GeForce RTX 2060 with Max-Q Design (6143 MiB)\n",
    ))
    monkeypatch.setattr(runtime, "_query_vram", lambda: ("NVIDIA GeForce RTX 2060", 6144, 5000))

    probe = runtime.probe_cuda("test-image")

    assert probe.available
    assert probe.device_id == "CUDA0"
    assert probe.total_mib == 6144


def test_host_runtime_parser_defaults_to_auto_3b_and_exposes_lifecycle_commands():
    parser = build_parser()
    start = parser.parse_args(["start"])
    assert start.model_variant == "3b"
    assert start.backend == "auto"
    assert parser.parse_args(["status"]).command == "status"
    assert parser.parse_args(["stop"]).command == "stop"
    analyze = parser.parse_args(["analyze", "--photo", "robot.png", "--model-variant", "7b"])
    assert analyze.model_variant == "7b"


def test_explicit_cuda_start_fails_clearly_when_probe_is_unavailable(tmp_path, monkeypatch):
    profile = get_model_profile("3b")
    for filename in (profile.model_filename, profile.mmproj_filename):
        (tmp_path / filename).write_bytes(b"local test weight")
    args = build_parser().parse_args([
        "start", "--backend", "cuda", "--models-dir", str(tmp_path),
    ])
    monkeypatch.setattr(runtime, "_exists", lambda kind, _name: kind == "image")
    monkeypatch.setattr(runtime, "probe_cuda", lambda _image: GPUProbe(
        available=False, reason="test driver unavailable",
    ))

    with pytest.raises(PodmanRuntimeError, match="backend=cuda was requested but CUDA is unavailable"):
        runtime.start_service(args)


def test_start_auto_passes_requested_backend_for_provenance(tmp_path, monkeypatch):
    profile = get_model_profile("3b")
    for filename in (profile.model_filename, profile.mmproj_filename):
        (tmp_path / filename).write_bytes(b"local test weight")
    args = build_parser().parse_args(["start", "--models-dir", str(tmp_path)])
    monkeypatch.setattr(
        "robo_anthro_score.podman_runtime._exists",
        lambda kind, _name: kind == "image",
    )
    monkeypatch.setattr("robo_anthro_score.podman_runtime.probe_cuda", lambda _image: GPUProbe(
        available=True, name="test GPU", device_id="CUDA0", total_mib=6144, free_mib=5000,
        passthrough_args=("--device=/dev/dxg",),
    ))
    monkeypatch.setattr("robo_anthro_score.podman_runtime._create_pod", lambda _pod: None)
    captured = {}

    def fake_launch(*args, **_kwargs):
        captured["backend"] = args[5]
        captured["requested_backend"] = args[6]
        return True, "ready"

    monkeypatch.setattr("robo_anthro_score.podman_runtime._launch_vlm", fake_launch)
    result = start_service(args)
    assert result["backend"] == "cuda"
    assert result["gpu"]["device_id"] == "CUDA0"
    assert captured == {"backend": "cuda", "requested_backend": "auto"}


def test_rootless_check_rejects_rootful_podman(monkeypatch):
    monkeypatch.setattr(runtime, "_run", lambda _args: subprocess.CompletedProcess(
        args=["podman", "info"], returncode=0,
        stdout=json.dumps({"host": {"security": {"rootless": False}}}),
    ))
    with pytest.raises(PodmanRuntimeError, match="requires rootless Podman"):
        runtime._require_rootless()


def test_stop_refuses_to_remove_an_unmanaged_pod(monkeypatch):
    args = build_parser().parse_args(["--pod-name", "other-pod", "stop"])
    monkeypatch.setattr(runtime, "_exists", lambda *_args: True)
    monkeypatch.setattr(runtime, "_inspect_pod", lambda _name: {"Labels": {}})
    monkeypatch.setattr(runtime, "_run", lambda *_args: pytest.fail("unmanaged pod must not be removed"))

    with pytest.raises(PodmanRuntimeError, match="not managed by robo-anthro-score"):
        runtime.stop_service(args)


def _prepare_oom_analysis(
    tmp_path, monkeypatch, *, enough_ram, backend="cuda", requested_backend="auto",
):
    profile = get_model_profile("3b")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    for filename in (profile.model_filename, profile.mmproj_filename):
        (model_dir / filename).write_bytes(b"local test model")
    photo = tmp_path / "robot.PNG"
    photo.write_bytes(b"photo bytes")
    artifact = tmp_path / "regression.joblib"
    artifact.write_bytes(b"trusted model")
    artifact.with_suffix(".joblib.json").write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "results"
    args = build_parser().parse_args([
        "--pod-name", "managed-test", "analyze", "--photo", str(photo),
        "--regression-artifact", str(artifact), "--output-dir", str(output_dir),
        "--output-name", "analysis.json",
    ])
    labels = {
        "io.roboanthro.model_variant": "3b",
        "io.roboanthro.backend": backend,
        "io.roboanthro.requested_backend": requested_backend,
        "io.roboanthro.model_dir": str(model_dir),
    }
    if backend == "cuda":
        labels["io.roboanthro.gpu_device"] = "CUDA0"
    monkeypatch.setattr(runtime, "_active_service", lambda _pod: ({}, labels))
    monkeypatch.setattr(runtime, "_exists", lambda kind, _name: kind in {"image", "container"})
    monkeypatch.setattr(runtime, "_container_logs", lambda _name: "llama-server log")
    monkeypatch.setattr(runtime, "_check_cpu_memory", lambda _profile: (
        enough_ram, "test RAM reserve sufficient" if enough_ram else "20% reserve would not remain",
    ))
    launches = []

    def fake_launch(*launch_args, **_kwargs):
        launches.append(launch_args)
        return True, "CPU server ready"

    monkeypatch.setattr(runtime, "_launch_vlm", fake_launch)
    commands = []

    def fake_run(command):
        commands.append(command)
        if command[0] == "rm":
            return subprocess.CompletedProcess(command, 0, "removed")
        if command[0] == "run" and "ROBO_VLM_BACKEND=cpu" in command:
            if backend == "cpu" and requested_backend == "cpu":
                return subprocess.CompletedProcess(command, 1, "CPU out of memory")
            (output_dir / "analysis.json").write_text("{}", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, "{\"status\": \"ok\"}")
        if command[0] == "run":
            return subprocess.CompletedProcess(command, 1, "CUDA out of memory")
        raise AssertionError(f"unexpected Podman command: {command}")

    monkeypatch.setattr(runtime, "_run", fake_run)
    return args, commands, launches, output_dir / "analysis.json"


def test_auto_retries_inference_cuda_oom_on_cpu_with_same_model(tmp_path, monkeypatch):
    args, commands, launches, output_path = _prepare_oom_analysis(
        tmp_path, monkeypatch, enough_ram=True,
    )

    output = runtime.analyze_photo(args)

    assert output == "{\"status\": \"ok\"}"
    assert output_path.is_file()
    assert len(launches) == 1
    assert launches[0][4].variant == "3b"
    assert launches[0][5:7] == ("cpu", "auto")
    assert "20% RAM reserve" in launches[0][7]
    assert any("/input/photo.png:ro" in argument for argument in commands[0])
    assert "ROBO_VLM_DEVICE=CUDA0" in commands[0]
    assert "ROBO_VLM_BACKEND=cpu" in commands[-1]
    assert not any("ROBO_VLM_DEVICE=" in argument for argument in commands[-1])
    assert any(argument.startswith("ROBO_VLM_FALLBACK_REASON=") for argument in commands[-1])


def test_auto_cuda_oom_does_not_retry_when_cpu_reserve_is_insufficient(tmp_path, monkeypatch):
    args, _commands, launches, output_path = _prepare_oom_analysis(
        tmp_path, monkeypatch, enough_ram=False,
    )

    with pytest.raises(PodmanRuntimeError, match="CPU fallback is unsafe.*no result was produced"):
        runtime.analyze_photo(args)

    assert launches == []
    assert not output_path.exists()


def test_explicit_cpu_oom_returns_actionable_error_without_partial_result(tmp_path, monkeypatch):
    args, commands, launches, output_path = _prepare_oom_analysis(
        tmp_path, monkeypatch, enough_ram=True, backend="cpu", requested_backend="cpu",
    )

    with pytest.raises(PodmanRuntimeError, match="memory on backend=cpu; no result was produced"):
        runtime.analyze_photo(args)

    assert commands and "ROBO_VLM_BACKEND=cpu" in commands[0]
    assert launches == []
    assert not output_path.exists()


@pytest.mark.parametrize(("free_after", "expected_ready"), [(4000, True), (4900, False)])
def test_cuda_launch_verifies_offload_using_measured_vram_delta(
    tmp_path, monkeypatch, free_after, expected_ready,
):
    commands = []
    monkeypatch.setattr(runtime, "_run", lambda command: (
        commands.append(command) or subprocess.CompletedProcess(command, 0, "started")
    ))
    monkeypatch.setattr(runtime, "_wait_for_health", lambda *_args: (True, '{"status":"ok"}'))
    monkeypatch.setattr(runtime, "_container_logs", lambda _name: "model loaded without layer logs")
    monkeypatch.setattr(runtime, "_query_vram", lambda: ("test GPU", 6144, free_after))
    probe = GPUProbe(
        available=True, name="test GPU", device_id="CUDA0", total_mib=6144,
        free_mib=5000, passthrough_args=("--device=/dev/dxg",),
    )

    ready, detail = runtime._launch_vlm(
        "test-pod", "test-server", "test-image", tmp_path, get_model_profile("3b"),
        "cuda", "auto", None, probe, 30,
    )

    assert ready is expected_ready
    assert "--device" in commands[0]
    assert commands[0][commands[0].index("--device") + 1] == "CUDA0"
    assert "--device=/dev/dxg" in commands[0]
    if expected_ready:
        assert "GPU-memory decrease after model load: 1000 MiB" in detail
    else:
        assert "free-memory delta: 100 MiB" in detail


def test_auto_start_falls_back_to_cpu_after_cuda_startup_failure(tmp_path, monkeypatch):
    profile = get_model_profile("3b")
    for filename in (profile.model_filename, profile.mmproj_filename):
        (tmp_path / filename).write_bytes(b"local test weight")
    args = build_parser().parse_args(["start", "--models-dir", str(tmp_path)])
    monkeypatch.setattr(runtime, "_exists", lambda kind, _name: kind == "image")
    monkeypatch.setattr(runtime, "probe_cuda", lambda _image: GPUProbe(
        available=True, name="test GPU", device_id="CUDA0", total_mib=6144,
        free_mib=5000, passthrough_args=("--device=/dev/dxg",),
    ))
    monkeypatch.setattr(runtime, "_create_pod", lambda _pod: None)
    removed = []
    monkeypatch.setattr(runtime, "_remove_container", lambda name: removed.append(name))
    monkeypatch.setattr(runtime, "_remove_pod", lambda _pod: pytest.fail("successful CPU fallback should keep the pod"))
    monkeypatch.setattr(runtime, "_check_cpu_memory", lambda _profile: (True, "20% RAM reserve verified"))
    launches = []

    def fake_launch(*launch_args, **_kwargs):
        launches.append(launch_args)
        if launch_args[5] == "cuda":
            return False, "CUDA initialization failed"
        return True, "CPU server ready"

    monkeypatch.setattr(runtime, "_launch_vlm", fake_launch)

    result = runtime.start_service(args)

    assert [call[5] for call in launches] == ["cuda", "cpu"]
    assert all(call[4].variant == "3b" for call in launches)
    assert launches[1][6] == "auto"
    assert "CUDA initialization/load failed" in launches[1][7]
    assert removed == ["robo-anthro-vlm-server"]
    assert result["backend"] == "cpu"
    assert result["model_variant"] == "3b"
    assert result["fallback_reason"]
