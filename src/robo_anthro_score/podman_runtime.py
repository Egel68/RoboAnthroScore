"""Rootless Podman lifecycle manager for the local VLM + CLI pod."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from .vlm_client import DEFAULT_MODEL_VARIANT, MODEL_PROFILES, VLMModelProfile, get_model_profile

DEFAULT_POD_NAME = "robo-anthro-vlm"
DEFAULT_VLM_CONTAINER = f"{DEFAULT_POD_NAME}-server"
DEFAULT_VLM_IMAGE = "localhost/robo-anthro-vlm:b12032-cuda12.8.1"
DEFAULT_APP_IMAGE = "localhost/robo-anthro-app:latest"
DEFAULT_MODEL_DIR = Path.home() / "models"
DEFAULT_REGRESSION_ARTIFACT = Path("results/regression/primary-ridge-18.joblib")
DEFAULT_RESULTS_DIR = Path("results/vlm")
DEFAULT_WEB_POD_NAME = "robo-anthro-web"
DEFAULT_WEB_HOST_PORT = 8080
WEB_UI_PORT = 8080
WEB_BACKEND_PORT = 8001
WEB_VLM_PORT = 9931
DEFAULT_WEB_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MEMORY_RESERVE_FRACTION = 0.20
DEFAULT_START_TIMEOUT_SECONDS = 600
DEFAULT_CONTEXT_SIZE = 8192
DEFAULT_PARALLEL_SLOTS = 1
DEFAULT_IMAGE_MIN_TOKENS = 1024
MIN_GPU_MEMORY_DELTA_MIB = 128
MANAGED_POD_LABEL = "io.roboanthro.managed_by"
MANAGED_POD_VALUE = "robo-anthro-score"


class PodmanRuntimeError(RuntimeError):
    """A local Podman/model/runtime precondition failed."""


@dataclass(frozen=True, slots=True)
class GPUProbe:
    available: bool
    reason: str | None = None
    name: str | None = None
    device_id: str | None = None
    total_mib: int | None = None
    free_mib: int | None = None
    passthrough_args: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MemoryBudget:
    total_mib: int
    available_mib: int
    source: str


def _run(arguments: Sequence[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["podman", *arguments],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise PodmanRuntimeError("Podman executable was not found; install and configure rootless Podman") from exc


def _require_success(result: subprocess.CompletedProcess[str], operation: str) -> str:
    if result.returncode != 0:
        detail = result.stdout.strip() or f"exit code {result.returncode}"
        raise PodmanRuntimeError(f"{operation} failed: {detail}")
    return result.stdout.strip()


def _require_rootless() -> None:
    """Refuse to operate on a rootful or unverifiable Podman context."""
    result = _run(["info", "--format", "json"])
    if result.returncode != 0:
        raise PodmanRuntimeError(f"Could not verify Podman rootless mode: {result.stdout.strip()}")
    try:
        info = json.loads(result.stdout)
        rootless = info.get("host", {}).get("security", {}).get("rootless")
    except (json.JSONDecodeError, AttributeError) as exc:
        raise PodmanRuntimeError("Podman info did not expose host.security.rootless") from exc
    if rootless is not True:
        raise PodmanRuntimeError(
            "This CLI requires rootless Podman; the selected Podman context is not verified as rootless"
        )


def _gpu_passthrough_args() -> tuple[str, ...] | None:
    """Return least-privilege device and read-only WSL driver mounts, if available."""
    dxg = Path("/dev/dxg")
    wsl_lib = Path("/usr/lib/wsl/lib")
    wsl_drivers = Path("/usr/lib/wsl/drivers")
    if dxg.exists():
        if not wsl_lib.is_dir() or not wsl_drivers.is_dir():
            return None
        return (
            "--device=/dev/dxg",
            f"--volume={wsl_lib}:/usr/lib/wsl/lib:ro",
            f"--volume={wsl_drivers}:/usr/lib/wsl/drivers:ro",
        )

    nvidia_devices = tuple(
        str(path) for path in (
            Path("/dev/nvidia0"),
            Path("/dev/nvidiactl"),
            Path("/dev/nvidia-uvm"),
            Path("/dev/nvidia-uvm-tools"),
        ) if path.exists()
    )
    if nvidia_devices and shutil.which("nvidia-smi"):
        return tuple(f"--device={device}" for device in nvidia_devices)
    return None


def _query_vram() -> tuple[str, int, int] | None:
    """Read total/free VRAM from the host driver; values are MiB."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        wsl_smi = Path("/usr/lib/wsl/lib/nvidia-smi")
        executable = str(wsl_smi) if wsl_smi.is_file() else None
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    line = next((item.strip() for item in result.stdout.splitlines() if item.strip()), "")
    fields = [item.strip() for item in line.split(",")]
    if len(fields) < 3:
        return None
    try:
        return fields[0], int(fields[1]), int(fields[2])
    except ValueError:
        return None


def probe_cuda(image: str) -> GPUProbe:
    """Probe CUDA backend/device inside rootless Podman without starting inference."""
    passthrough = _gpu_passthrough_args()
    if passthrough is None:
        return GPUProbe(False, "no supported GPU device passthrough was found")
    command = [
        "run", "--rm", "--pull=never", *passthrough,
        "--env", "LD_LIBRARY_PATH=/usr/local/lib/llama.cpp:/usr/local/cuda/lib64:/usr/lib/wsl/lib",
        "--entrypoint", "/usr/local/bin/llama-server", image, "--list-devices",
    ]
    result = _run(command)
    output = result.stdout.strip()
    if result.returncode != 0:
        return GPUProbe(False, f"in-pod CUDA probe failed: {output[-500:]}", passthrough_args=passthrough)
    device_match = re.search(r"(?im)^\s*(CUDA\d+)\s*:\s*(.+)$", output)
    if device_match is None:
        return GPUProbe(False, f"llama-server found no CUDA device: {output[-500:]}", passthrough_args=passthrough)
    device_id = device_match.group(1).strip()
    llama_device_name = device_match.group(2).strip()
    vram = _query_vram()
    if vram is None:
        return GPUProbe(False, "CUDA device is visible, but VRAM total/free could not be verified",
                        name=llama_device_name, device_id=device_id, passthrough_args=passthrough)
    name, total_mib, free_mib = vram
    if total_mib <= 0 or free_mib < 0 or free_mib > total_mib:
        return GPUProbe(False, f"invalid VRAM reading ({free_mib}/{total_mib} MiB)",
                        name=name, device_id=device_id, total_mib=total_mib,
                        free_mib=free_mib, passthrough_args=passthrough)
    return GPUProbe(True, name=name, device_id=device_id, total_mib=total_mib,
                    free_mib=free_mib, passthrough_args=passthrough)


def _cgroup_controller_path(controller: str) -> str | None:
    try:
        lines = Path("/proc/self/cgroup").read_text(encoding="ascii").splitlines()
    except OSError:
        return None
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, path = fields
        if controller == "v2" and hierarchy == "0" and not controllers:
            return path
        if controller == "memory" and "memory" in controllers.split(","):
            return path
    return None


def _cgroup_ancestor_directories(base: Path, relative_path: str | None) -> list[Path]:
    root = base.resolve()
    candidate = (root / relative_path.lstrip("/")) if relative_path else root
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        return []
    directories: list[Path] = []
    current = candidate
    while current.is_relative_to(root):
        if current.is_dir():
            directories.append(current)
        if current == root:
            break
        current = current.parent
    return directories


def system_memory_budget() -> MemoryBudget | None:
    """Use the tightest effective cgroup ancestor limit, then host MemAvailable."""
    constraints: list[tuple[int, int, str]] = []
    cgroup_specs = (
        (Path("/sys/fs/cgroup"), _cgroup_controller_path("v2"),
         "memory.max", "memory.current"),
        (Path("/sys/fs/cgroup/memory"), _cgroup_controller_path("memory"),
         "memory.limit_in_bytes", "memory.usage_in_bytes"),
    )
    for base, relative, limit_name, current_name in cgroup_specs:
        for directory in _cgroup_ancestor_directories(base, relative):
            limit_path = directory / limit_name
            current_path = directory / current_name
            try:
                raw_limit = limit_path.read_text(encoding="ascii").strip()
                if raw_limit == "max":
                    continue
                limit = int(raw_limit)
                current = int(current_path.read_text(encoding="ascii").strip())
                if 0 < limit < 1 << 60:
                    constraints.append((limit, max(0, limit - current), str(limit_path)))
            except (OSError, ValueError):
                continue
    if constraints:
        effective_limit = min(limit for limit, _, _ in constraints)
        effective_available = min(available for _, available, _ in constraints)
        sources = ", ".join(path for _, _, path in constraints)
        return MemoryBudget(
            total_mib=effective_limit // 2**20,
            available_mib=effective_available // 2**20,
            source=f"effective cgroup ancestor limit ({sources})",
        )

    try:
        values: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            key, _, raw_value = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(raw_value.strip().split()[0]) * 1024
        if values.get("MemTotal", 0) > 0 and values.get("MemAvailable", 0) >= 0:
            return MemoryBudget(values["MemTotal"] // 2**20,
                                values["MemAvailable"] // 2**20,
                                "host /proc/meminfo")
    except (OSError, ValueError, IndexError):
        pass
    return None


def _check_cpu_memory(profile: VLMModelProfile) -> tuple[bool, str]:
    budget = system_memory_budget()
    if budget is None:
        return False, "system memory limit and available RAM could not be verified"
    reserve_mib = math.ceil(budget.total_mib * MEMORY_RESERVE_FRACTION)
    required_mib = profile.estimated_cpu_peak_mib
    remaining_mib = budget.available_mib - required_mib
    if remaining_mib < reserve_mib:
        return False, (
            f"CPU fallback requires an estimated {required_mib} MiB for {profile.variant}, "
            f"but only {budget.available_mib} MiB of {budget.total_mib} MiB is available; "
            f"the {reserve_mib} MiB reserve would not remain ({budget.source})"
        )
    return True, (
        f"CPU memory budget verified: estimated peak {required_mib} MiB; "
        f"{remaining_mib} MiB remains of {budget.total_mib} MiB ({budget.source})"
    )


def _model_files(model_dir: Path, profile: VLMModelProfile) -> tuple[Path, Path]:
    directory = model_dir.expanduser().resolve()
    model = directory / profile.model_filename
    mmproj = directory / profile.mmproj_filename
    missing = [path.name for path in (model, mmproj) if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise PodmanRuntimeError(
            f"Model variant {profile.variant} is not installed in {directory}: {', '.join(missing)}. "
            "Place the matching GGUF files there; no model is downloaded or substituted automatically."
        )
    return model, mmproj


def _exists(kind: str, name: str) -> bool:
    result = _run([kind, "exists", name])
    return result.returncode == 0


def _inspect_pod(name: str) -> dict[str, object] | None:
    result = _run(["pod", "inspect", name])
    if result.returncode != 0:
        return None
    try:
        value = json.loads(result.stdout)
        item = value[0] if isinstance(value, list) and value else value
        return item if isinstance(item, dict) else None
    except json.JSONDecodeError:
        return None


def _pod_labels(info: dict[str, object]) -> dict[str, str]:
    labels = info.get("Labels")
    return labels if isinstance(labels, dict) else {}


def _require_managed_pod(name: str) -> dict[str, object]:
    info = _inspect_pod(name)
    if info is None:
        raise PodmanRuntimeError(f"Could not inspect pod {name}; refusing to modify or remove it")
    if _pod_labels(info).get(MANAGED_POD_LABEL) != MANAGED_POD_VALUE:
        raise PodmanRuntimeError(
            f"Pod {name} is not managed by robo-anthro-score; refusing to modify or remove it. "
            "Choose a different --pod-name."
        )
    return info


def _inspect_container(name: str) -> dict[str, object] | None:
    result = _run(["container", "inspect", name])
    if result.returncode != 0:
        return None
    try:
        value = json.loads(result.stdout)
        item = value[0] if isinstance(value, list) and value else value
        return item if isinstance(item, dict) else None
    except json.JSONDecodeError:
        return None


def _container_labels(info: dict[str, object]) -> dict[str, str]:
    config = info.get("Config")
    labels = config.get("Labels") if isinstance(config, dict) else None
    return labels if isinstance(labels, dict) else {}


def _container_running(info: dict[str, object]) -> bool:
    state = info.get("State")
    return bool(state.get("Running")) if isinstance(state, dict) else False


def _container_logs(name: str) -> str:
    return _run(["logs", name]).stdout


def _wait_for_health(name: str, timeout_seconds: int) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_seconds
    last_error = "health endpoint is not ready"
    while time.monotonic() < deadline:
        info = _inspect_container(name)
        if info is None or not _container_running(info):
            logs = _container_logs(name)
            return False, logs[-4000:] or "VLM container exited before readiness"
        health = _run(["exec", name, "curl", "--fail", "--silent", "--show-error",
                       "http://127.0.0.1:9931/health"])
        if health.returncode == 0:
            return True, health.stdout.strip()
        last_error = health.stdout.strip()[-500:] or last_error
        time.sleep(1)
    return False, f"readiness timed out after {timeout_seconds}s: {last_error}\n{_container_logs(name)[-4000:]}"


def _has_cuda_offload(logs: str) -> bool:
    return any(int(number) > 0 for number in re.findall(
        r"(?i)offloaded\s+(\d+)\s*/\s*\d+\s+layers?\s+to\s+(?:GPU|CUDA)", logs
    ))


def _remove_container(name: str) -> None:
    if _exists("container", name):
        result = _run(["rm", "--force", name])
        _require_success(result, f"removing container {name}")


def _server_command(
    profile: VLMModelProfile,
    backend: str,
    margin_mib: int | None,
    device_id: str | None = None,
) -> list[str]:
    command = [
        "--model", f"/models/{profile.model_filename}",
        "--mmproj", f"/models/{profile.mmproj_filename}",
        "--alias", profile.alias,
        "--host", "127.0.0.1",
        "--port", "9931",
        "--ctx-size", str(DEFAULT_CONTEXT_SIZE),
        "--parallel", str(DEFAULT_PARALLEL_SLOTS),
        "--image-min-tokens", str(DEFAULT_IMAGE_MIN_TOKENS),
    ]
    if backend == "cuda":
        command.extend([
            "--device", device_id or "CUDA0",
            "--n-gpu-layers", "auto",
            "--fit", "on",
            "--fit-target", str(margin_mib or 1024),
        ])
    else:
        command.extend(["--device", "none", "--n-gpu-layers", "0", "--fit", "off"])
    return command


def _launch_vlm(
    pod: str,
    container: str,
    image: str,
    model_dir: Path,
    profile: VLMModelProfile,
    backend: str,
    requested_backend: str,
    fallback_reason: str | None,
    gpu_probe: GPUProbe | None,
    timeout_seconds: int,
) -> tuple[bool, str]:
    labels = {
        "io.roboanthro.model_variant": profile.variant,
        "io.roboanthro.model": profile.alias,
        "io.roboanthro.quantization": profile.quantization,
        "io.roboanthro.mmproj_quantization": profile.mmproj_quantization,
        "io.roboanthro.model_dir": str(model_dir.resolve()),
        "io.roboanthro.backend": backend,
        "io.roboanthro.requested_backend": requested_backend,
    }
    if backend == "cuda" and gpu_probe and gpu_probe.device_id:
        labels["io.roboanthro.gpu_device"] = gpu_probe.device_id
    if fallback_reason:
        labels["io.roboanthro.fallback_reason"] = fallback_reason[:300]
    command = [
        "run", "--detach", "--pull=never", "--pod", pod, "--name", container,
        "--volume", f"{model_dir.resolve()}:/models:ro",
        "--env", "ROBO_VLM_MODEL_VARIANT=" + profile.variant,
        "--env", "ROBO_VLM_BACKEND=" + backend,
        "--env", "LD_LIBRARY_PATH=/usr/local/lib/llama.cpp:/usr/local/cuda/lib64:/usr/lib/wsl/lib:/usr/local/lib/llama.cpp/stubs",
    ]
    for key, value in labels.items():
        command.extend(["--label", f"{key}={value}"])
    if backend == "cuda" and gpu_probe is not None:
        command.extend(gpu_probe.passthrough_args)
    command.extend([
        image,
        *_server_command(
            profile, backend,
            math.ceil(gpu_probe.total_mib * MEMORY_RESERVE_FRACTION)
            if backend == "cuda" and gpu_probe and gpu_probe.total_mib else None,
            gpu_probe.device_id if backend == "cuda" and gpu_probe else None,
        ),
    ])
    launched = _run(command)
    if launched.returncode != 0:
        return False, launched.stdout.strip()[-4000:] or f"podman run exited {launched.returncode}"
    ready, detail = _wait_for_health(container, timeout_seconds)
    if not ready:
        return False, detail
    if backend == "cuda":
        logs = _container_logs(container)
        vram = _query_vram()
        if vram is None:
            return False, "VRAM could not be re-read after loading the model"
        _, total_mib, free_mib = vram
        free_before = gpu_probe.free_mib if gpu_probe else None
        memory_delta = free_before - free_mib if free_before is not None else None
        log_confirms_offload = _has_cuda_offload(logs)
        if not log_confirms_offload and (
            memory_delta is None or memory_delta < MIN_GPU_MEMORY_DELTA_MIB
        ):
            return False, (
                "llama-server became healthy but neither logs nor measured VRAM use confirm CUDA offload "
                f"(free-memory delta: {memory_delta} MiB; required at least {MIN_GPU_MEMORY_DELTA_MIB} MiB)\n"
                + logs[-3000:]
            )
        required_free = math.ceil(total_mib * MEMORY_RESERVE_FRACTION)
        if free_mib < required_free:
            return False, (
                f"CUDA inference would leave {free_mib} MiB free, below the required "
                f"20% reserve ({required_free} MiB of {total_mib} MiB)"
            )
        device_id = gpu_probe.device_id if gpu_probe and gpu_probe.device_id else "CUDA0"
        detail = (
            f"{detail}; {device_id} GPU-memory decrease after model load: "
            f"{memory_delta if memory_delta is not None else 'unavailable'} MiB; "
            f"{free_mib} MiB free of {total_mib} MiB (20% reserve: {required_free} MiB)"
        )
    return True, detail


def _create_pod(pod: str, publish: Sequence[str] = ()) -> None:
    command = ["pod", "create", "--name", pod, "--label",
               f"{MANAGED_POD_LABEL}={MANAGED_POD_VALUE}"]
    for mapping in publish:
        command.extend(["--publish", mapping])
    result = _run(command)
    _require_success(result, f"creating pod {pod}")


def _remove_pod(pod: str) -> None:
    if _exists("pod", pod):
        _require_managed_pod(pod)
        result = _run(["pod", "rm", "--force", pod])
        _require_success(result, f"removing managed pod {pod}")


def _clean_label_value(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def start_service(args: argparse.Namespace) -> dict[str, object]:
    profile = get_model_profile(args.model_variant)
    model_dir = args.models_dir.expanduser().resolve()
    _model_files(model_dir, profile)
    if not _exists("image", args.vlm_image):
        raise PodmanRuntimeError(
            f"VLM image {args.vlm_image} is not available locally; build it first with "
            "podman build --file Containerfile.vlm --tag localhost/robo-anthro-vlm:b12032-cuda12.8.1 ."
        )
    if _exists("pod", DEFAULT_WEB_POD_NAME):
        raise PodmanRuntimeError(
            f"Web pod {DEFAULT_WEB_POD_NAME} is running; run robo-vlm-podman web stop before "
            "starting the CLI VLM pod (both load the same model into RAM/VRAM)."
        )

    pod = args.pod_name
    container = f"{pod}-server"
    if _exists("pod", pod):
        _require_managed_pod(pod)
        info = _inspect_container(container)
        if info is not None and _container_running(info):
            labels = _container_labels(info)
            if (labels.get("io.roboanthro.model_variant") == profile.variant
                    and labels.get("io.roboanthro.requested_backend") == args.backend):
                ready, detail = _wait_for_health(container, min(args.timeout, 30))
                if ready:
                    return {
                        "state": "running", "pod": pod, "model_variant": profile.variant,
                        "backend": labels.get("io.roboanthro.backend"),
                        "fallback_reason": labels.get("io.roboanthro.fallback_reason"),
                        "ready": True, "detail": detail,
                    }
            raise PodmanRuntimeError(
                f"Managed pod {pod} is running with a different or unverifiable model/backend; "
                "stop this managed pod explicitly before changing configuration"
            )
        raise PodmanRuntimeError(
            f"Managed pod {pod} exists but its VLM container is not running; use robo-vlm-podman stop"
        )

    gpu_probe: GPUProbe | None = None
    if args.backend in {"auto", "cuda"}:
        gpu_probe = probe_cuda(args.vlm_image)
    if args.backend == "cuda" and (gpu_probe is None or not gpu_probe.available):
        reason = gpu_probe.reason if gpu_probe else "CUDA probe was not performed"
        raise PodmanRuntimeError(f"backend=cuda was requested but CUDA is unavailable: {reason}")

    actual_backend = "cuda" if args.backend in {"auto", "cuda"} and gpu_probe and gpu_probe.available else "cpu"
    fallback_reason: str | None = None
    if args.backend == "auto" and actual_backend == "cpu":
        fallback_reason = _clean_label_value(gpu_probe.reason if gpu_probe else "GPU probe unavailable")
    if actual_backend == "cpu":
        enough, memory_detail = _check_cpu_memory(profile)
        if not enough:
            raise PodmanRuntimeError(f"CPU fallback is unsafe: {memory_detail}")

    _create_pod(pod)
    launched, detail = _launch_vlm(
        pod, container, args.vlm_image, model_dir, profile, actual_backend, args.backend,
        fallback_reason, gpu_probe, args.timeout,
    )
    if not launched and actual_backend == "cuda" and args.backend == "auto":
        _remove_container(container)
        fallback_reason = _clean_label_value("CUDA initialization/load failed: " + detail[:240])
        enough, memory_detail = _check_cpu_memory(profile)
        if not enough:
            _remove_pod(pod)
            raise PodmanRuntimeError(
                f"CUDA startup failed and CPU fallback is unsafe: {fallback_reason}; {memory_detail}"
            )
        actual_backend = "cpu"
        launched, detail = _launch_vlm(
            pod, container, args.vlm_image, model_dir, profile, actual_backend, args.backend,
            fallback_reason, None, args.timeout,
        )

    if not launched:
        _remove_pod(pod)
        raise PodmanRuntimeError(f"VLM startup failed on backend={actual_backend}: {detail}")

    return {
        "state": "running", "pod": pod, "model_variant": profile.variant,
        "model": profile.alias, "quantization": profile.quantization,
        "mmproj_quantization": profile.mmproj_quantization,
        "backend": actual_backend, "fallback_reason": fallback_reason,
        "gpu": ({"name": gpu_probe.name, "device_id": gpu_probe.device_id,
                 "total_mib": gpu_probe.total_mib,
                 "free_before_load_mib": gpu_probe.free_mib}
                if gpu_probe and gpu_probe.available else None),
        "ready": True, "detail": detail,
    }


def _active_service(pod: str) -> tuple[dict[str, object], dict[str, str]]:
    if not _exists("pod", pod):
        raise PodmanRuntimeError(f"Pod {pod} is not running; use the start command first")
    _require_managed_pod(pod)
    container = f"{pod}-server"
    info = _inspect_container(container)
    if info is None or not _container_running(info):
        raise PodmanRuntimeError(f"VLM server in pod {pod} is not running")
    labels = _container_labels(info)
    if not labels.get("io.roboanthro.model_variant") or labels.get("io.roboanthro.backend") not in {"cpu", "cuda"}:
        raise PodmanRuntimeError("VLM container is missing runtime provenance labels; stop and restart the pod")
    if labels.get("io.roboanthro.backend") == "cuda" and not labels.get("io.roboanthro.gpu_device"):
        raise PodmanRuntimeError("CUDA VLM container is missing device provenance; stop and restart the pod")
    ready, detail = _wait_for_health(container, 10)
    if not ready:
        raise PodmanRuntimeError(f"VLM service is not ready: {detail}")
    return info, labels


def service_status(args: argparse.Namespace) -> dict[str, object]:
    if not _exists("pod", args.pod_name):
        return {"state": "stopped", "pod": args.pod_name}
    pod_info = _inspect_pod(args.pod_name)
    if pod_info is None:
        return {"state": "error", "pod": args.pod_name, "detail": "pod inspect failed"}
    if _pod_labels(pod_info).get(MANAGED_POD_LABEL) != MANAGED_POD_VALUE:
        return {"state": "unmanaged", "pod": args.pod_name,
                "detail": "pod is not managed by robo-anthro-score; no changes were made"}
    container = f"{args.pod_name}-server"
    info = _inspect_container(container)
    if info is None:
        return {"state": "error", "pod": args.pod_name, "detail": "VLM container is missing"}
    labels = _container_labels(info)
    ready, detail = _wait_for_health(container, 5) if _container_running(info) else (False, "container is stopped")
    return {
        "state": "running" if _container_running(info) else "stopped",
        "pod": args.pod_name,
        "model_variant": labels.get("io.roboanthro.model_variant"),
        "model": labels.get("io.roboanthro.model"),
        "quantization": labels.get("io.roboanthro.quantization"),
        "mmproj_quantization": labels.get("io.roboanthro.mmproj_quantization"),
        "backend": labels.get("io.roboanthro.backend"),
        "requested_backend": labels.get("io.roboanthro.requested_backend"),
        "device_id": labels.get("io.roboanthro.gpu_device"),
        "fallback_reason": labels.get("io.roboanthro.fallback_reason"),
        "ready": ready,
        "detail": detail,
        "ports_published": False,
    }


def stop_service(args: argparse.Namespace) -> dict[str, object]:
    if not _exists("pod", args.pod_name):
        return {"state": "stopped", "pod": args.pod_name, "already_stopped": True}
    _require_managed_pod(args.pod_name)
    result = _run(["pod", "rm", "--force", args.pod_name])
    _require_success(result, f"stopping managed pod {args.pod_name}")
    return {"state": "stopped", "pod": args.pod_name,
            "local_models_and_results_preserved": True}


def _is_memory_exhaustion(detail: str) -> bool:
    lowered = detail.casefold()
    return any(marker in lowered for marker in (
        "out of memory", "memory allocation failed", "failed to allocate",
        "not enough memory", "insufficient memory", "cannot allocate memory",
        "std::bad_alloc", "cublas_status_alloc_failed",
    ))


def _analysis_container_command(
    args: argparse.Namespace,
    photo: Path,
    output_dir: Path,
    output_name: str,
    artifact: Path,
    variant: str,
    backend: str,
    fallback_reason: str | None,
    device_id: str | None = None,
) -> list[str]:
    photo_target = f"/input/photo{photo.suffix.casefold()}"
    command = [
        "run", "--rm", "--pull=never", "--pod", args.pod_name,
        "--volume", f"{photo}:{photo_target}:ro",
        "--volume", f"{output_dir}:/output:rw",
        "--volume", f"{artifact}:/models/regression.joblib:ro",
        "--volume", f"{artifact.with_suffix(artifact.suffix + '.json')}:/models/regression.joblib.json:ro",
        "--env", "ROBO_VLM_MODEL_VARIANT=" + variant,
        "--env", "ROBO_VLM_BACKEND=" + backend,
    ]
    if fallback_reason:
        command.extend(["--env", "ROBO_VLM_FALLBACK_REASON=" + fallback_reason])
    if backend == "cuda" and device_id:
        command.extend(["--env", "ROBO_VLM_DEVICE=" + device_id])
    command.extend([
        args.app_image,
        "--photo", photo_target,
        "--model-variant", variant,
        "--language", args.language,
        "--regression-artifact", "/models/regression.joblib",
        "--result-file", f"/output/{output_name}",
        "--max-missing", str(args.max_missing),
    ])
    return command


def analyze_photo(args: argparse.Namespace) -> str:
    _, labels = _active_service(args.pod_name)
    variant = labels["io.roboanthro.model_variant"]
    if args.model_variant and args.model_variant != variant:
        raise PodmanRuntimeError(
            f"Running pod uses model variant {variant}; it cannot be changed during analysis"
        )
    profile = get_model_profile(variant)
    photo = args.photo.expanduser().resolve()
    if not photo.is_file() or photo.stat().st_size == 0:
        raise PodmanRuntimeError(f"Photo is missing, empty, or not a regular file: {photo}")
    if not _exists("image", args.app_image):
        raise PodmanRuntimeError(
            f"App image {args.app_image} is not available locally; build it first with "
            "podman build --file Containerfile.app --tag localhost/robo-anthro-app:latest ."
        )
    artifact = args.regression_artifact.expanduser().resolve()
    metadata = artifact.with_suffix(artifact.suffix + ".json")
    if not artifact.is_file() or not metadata.is_file():
        raise PodmanRuntimeError(
            f"Regression artifact and metadata are required for end-to-end analysis: {artifact}"
        )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = args.output_name or f"{photo.stem}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    if Path(output_name).name != output_name or output_name in {".", ".."}:
        raise PodmanRuntimeError("output-name must be a filename, not a path")
    if not output_name.endswith(".json"):
        output_name += ".json"
    output_path = output_dir / output_name
    if output_path.exists() and not args.overwrite:
        raise PodmanRuntimeError(f"Result already exists: {output_path}; choose another name or use --overwrite")

    if photo.suffix.casefold() not in {".png", ".jpg", ".jpeg"}:
        raise PodmanRuntimeError("Photo extension must be .png, .jpg, or .jpeg")

    backend = labels["io.roboanthro.backend"]
    requested_backend = labels.get("io.roboanthro.requested_backend")
    if requested_backend not in {"auto", "cpu", "cuda"}:
        raise PodmanRuntimeError("VLM container is missing the requested-backend provenance label")
    fallback_reason = labels.get("io.roboanthro.fallback_reason")
    device_id = labels.get("io.roboanthro.gpu_device") if backend == "cuda" else None
    command = _analysis_container_command(
        args, photo, output_dir, output_name, artifact, variant, backend, fallback_reason, device_id,
    )
    result = _run(command)
    if result.returncode != 0:
        detail = result.stdout.strip()
        server_name = f"{args.pod_name}-server"
        logs = _container_logs(server_name)
        combined_detail = f"{detail}\n{logs}"
        can_fallback = backend == "cuda" and requested_backend == "auto" and _is_memory_exhaustion(combined_detail)
        if can_fallback:
            model_dir_value = labels.get("io.roboanthro.model_dir")
            if not model_dir_value:
                raise PodmanRuntimeError(
                    "CUDA inference ran out of memory, but model directory provenance is missing; "
                    "no result was produced and automatic CPU retry is unsafe"
                )
            model_dir = Path(model_dir_value).expanduser().resolve()
            _model_files(model_dir, profile)
            enough, memory_detail = _check_cpu_memory(profile)
            if not enough:
                raise PodmanRuntimeError(
                    f"CUDA inference ran out of memory and CPU fallback is unsafe: {memory_detail}; "
                    "no result was produced"
                )
            fallback_reason = (
                "CUDA inference ran out of memory; the same model was retried on CPU "
                "after verifying the 20% RAM reserve"
            )
            _remove_container(server_name)
            launched, launch_detail = _launch_vlm(
                args.pod_name, server_name, args.vlm_image, model_dir, profile,
                "cpu", "auto", fallback_reason, None, DEFAULT_START_TIMEOUT_SECONDS,
            )
            if not launched:
                _remove_pod(args.pod_name)
                raise PodmanRuntimeError(
                    f"CUDA inference ran out of memory and CPU fallback failed: {launch_detail}; "
                    "no analysis result was produced"
                )
            backend = "cpu"
            result = _run(_analysis_container_command(
                args, photo, output_dir, output_name, artifact, variant, backend, fallback_reason,
            ))
            if result.returncode != 0 and _is_memory_exhaustion(result.stdout):
                raise PodmanRuntimeError(
                    "CPU inference also exhausted memory; no analysis result was produced: "
                    + result.stdout.strip()
                )
            _require_success(result, "photo analysis after CUDA OOM CPU fallback")
        elif _is_memory_exhaustion(combined_detail):
            raise PodmanRuntimeError(
                f"VLM inference exhausted memory on backend={backend}; no result was produced: {detail}"
            )
        else:
            _require_success(result, "photo analysis")
    if not output_path.is_file():
        raise PodmanRuntimeError("CLI returned success but did not save the requested JSON result")
    return result.stdout


def _wait_for_http_health(
    container: str, port: int, path: str, timeout_seconds: int,
) -> tuple[bool, str]:
    """Wait for an app-image service health endpoint using its own Python runtime."""
    deadline = time.monotonic() + timeout_seconds
    last_error = "health endpoint is not ready"
    script = (
        "import sys, urllib.request; "
        f"urllib.request.urlopen('http://127.0.0.1:{port}{path}', timeout=5); "
        "sys.exit(0)"
    )
    while time.monotonic() < deadline:
        info = _inspect_container(container)
        if info is None or not _container_running(info):
            logs = _container_logs(container)
            return False, logs[-4000:] or f"{container} exited before readiness"
        health = _run(["exec", container, "python", "-c", script])
        if health.returncode == 0:
            return True, health.stdout.strip() or "ready"
        last_error = health.stdout.strip()[-500:] or last_error
        time.sleep(1)
    return False, (
        f"{container} readiness timed out after {timeout_seconds}s: {last_error}\n"
        f"{_container_logs(container)[-4000:]}"
    )


def _web_pod_containers(pod: str) -> tuple[str, str, str]:
    return f"{pod}-vlm", f"{pod}-backend", f"{pod}-ui"


def _web_container_running(name: str) -> bool:
    info = _inspect_container(name)
    return info is not None and _container_running(info)


def _launch_web_backend(
    pod: str, container: str, artifact: Path, profile: VLMModelProfile,
    app_image: str, host_port: int, max_upload_bytes: int, max_missing: int, language: str,
) -> list[str]:
    metadata = artifact.with_suffix(artifact.suffix + ".json")
    if not artifact.is_file() or not metadata.is_file():
        raise PodmanRuntimeError(
            f"Regression artifact or metadata is missing: {artifact} and its .json. "
            "The backend cannot issue percentage predictions without it."
        )
    return [
        "run", "--detach", "--pull=never", "--pod", pod, "--name", container,
        "--volume", f"{artifact.parent.resolve()}:/artifact:ro",
        "--env", f"ROBO_REGRESSION_ARTIFACT=/artifact/{artifact.name}",
        "--env", f"ROBO_VLM_ENDPOINT=http://127.0.0.1:{WEB_VLM_PORT}",
        "--env", f"ROBO_VLM_MODEL_VARIANT={profile.variant}",
        "--env", f"ROBO_WEB_MAX_UPLOAD_BYTES={max_upload_bytes}",
        "--env", f"ROBO_WEB_MAX_MISSING={max_missing}",
        "--env", f"ROBO_WEB_LANGUAGE={language}",
        "--label", f"io.roboanthro.host_port={host_port}",
        "--entrypoint", "robo-anthro-web-api",
        app_image,
    ]


def _launch_web_ui(
    pod: str, container: str, app_image: str, host_port: int, max_upload_bytes: int,
    max_missing: int, proxy_timeout_seconds: int,
) -> list[str]:
    return [
        "run", "--detach", "--pull=never", "--pod", pod, "--name", container,
        "--env", f"ROBO_BACKEND_URL=http://127.0.0.1:{WEB_BACKEND_PORT}",
        "--env", f"ROBO_WEB_HOST_PORT={host_port}",
        "--env", f"ROBO_WEB_MAX_UPLOAD_BYTES={max_upload_bytes}",
        "--env", f"ROBO_WEB_MAX_MISSING={max_missing}",
        "--env", f"ROBO_UI_PROXY_TIMEOUT_SECONDS={proxy_timeout_seconds}",
        "--label", f"io.roboanthro.host_port={host_port}",
        "--entrypoint", "robo-anthro-web-ui",
        app_image,
    ]


def _web_ready_services(pod: str, timeout_seconds: int) -> dict[str, dict[str, object]]:
    vlm_container, backend_container, ui_container = _web_pod_containers(pod)
    services: dict[str, dict[str, object]] = {}
    if not _web_container_running(vlm_container):
        services["vlm"] = {"ready": False, "detail": "container is not running"}
    else:
        ready, detail = _wait_for_health(vlm_container, timeout_seconds)
        services["vlm"] = {"ready": ready, "detail": detail}
    if not _web_container_running(backend_container):
        services["backend"] = {"ready": False, "detail": "container is not running"}
    else:
        ready, detail = _wait_for_http_health(
            backend_container, WEB_BACKEND_PORT, "/healthz", timeout_seconds,
        )
        services["backend"] = {"ready": ready, "detail": detail}
    if not _web_container_running(ui_container):
        services["ui"] = {"ready": False, "detail": "container is not running"}
    else:
        ready, detail = _wait_for_http_health(
            ui_container, WEB_UI_PORT, "/healthz", timeout_seconds,
        )
        services["ui"] = {"ready": ready, "detail": detail}
    return services


def web_start(args: argparse.Namespace) -> dict[str, object]:
    profile = get_model_profile(args.model_variant)
    model_dir = args.models_dir.expanduser().resolve()
    _model_files(model_dir, profile)
    artifact = args.regression_artifact.expanduser().resolve()
    for image, name in ((args.app_image, "application"), (args.vlm_image, "VLM")):
        if not _exists("image", image):
            raise PodmanRuntimeError(
                f"{name} image {image} is not available locally; build it first: "
                "podman build --file Containerfile.vlm --tag localhost/robo-anthro-vlm:b12032-cuda12.8.1 . "
                "and podman build --file Containerfile.app --tag localhost/robo-anthro-app:latest ."
            )
    if _exists("pod", args.pod_name):
        raise PodmanRuntimeError(
            f"CLI VLM pod {args.pod_name} is running; stop it before starting the web pod "
            "(both load the same model into RAM/VRAM)."
        )

    pod = args.web_pod_name
    vlm_container, backend_container, ui_container = _web_pod_containers(pod)
    if _exists("pod", pod):
        _require_managed_pod(pod)
        services = _web_ready_services(pod, min(args.timeout, 30))
        if all(service["ready"] for service in services.values()):
            return {
                "state": "running", "pod": pod, "ready": True, "services": services,
                "ui_url": f"http://127.0.0.1:{args.host_port}/", "host_port": args.host_port,
                "ports_published": {"ui": f"127.0.0.1:{args.host_port}", "backend": None, "vlm": None},
            }
        raise PodmanRuntimeError(
            f"Managed web pod {pod} exists but is not fully ready; run web stop before restarting"
        )

    gpu_probe: GPUProbe | None = None
    if args.backend in {"auto", "cuda"}:
        gpu_probe = probe_cuda(args.vlm_image)
    if args.backend == "cuda" and (gpu_probe is None or not gpu_probe.available):
        reason = gpu_probe.reason if gpu_probe else "CUDA probe was not performed"
        raise PodmanRuntimeError(f"backend=cuda was requested but CUDA is unavailable: {reason}")
    actual_backend = (
        "cuda" if args.backend in {"auto", "cuda"} and gpu_probe and gpu_probe.available else "cpu"
    )
    fallback_reason: str | None = None
    if args.backend == "auto" and actual_backend == "cpu":
        fallback_reason = _clean_label_value(
            gpu_probe.reason if gpu_probe else "GPU probe unavailable"
        )
    if actual_backend == "cpu":
        enough, memory_detail = _check_cpu_memory(profile)
        if not enough:
            raise PodmanRuntimeError(f"CPU fallback is unsafe: {memory_detail}")

    _create_pod(pod, publish=(f"127.0.0.1:{args.host_port}:{WEB_UI_PORT}",))
    try:
        launched, vlm_detail = _launch_vlm(
            pod, vlm_container, args.vlm_image, model_dir, profile, actual_backend,
            args.backend, fallback_reason, gpu_probe, args.timeout,
        )
        if not launched:
            raise PodmanRuntimeError(
                f"VLM startup failed on backend={actual_backend}: {vlm_detail}"
            )

        backend_command = _launch_web_backend(
            pod, backend_container, artifact, profile, args.app_image,
            args.host_port, args.max_upload_bytes, args.max_missing, args.language,
        )
        result = _run(backend_command)
        if result.returncode != 0:
            raise PodmanRuntimeError(
                f"backend container failed to start: {result.stdout.strip()[-2000:]}"
            )
        backend_ready, backend_detail = _wait_for_http_health(
            backend_container, WEB_BACKEND_PORT, "/healthz", args.timeout,
        )
        if not backend_ready:
            raise PodmanRuntimeError(f"backend is not ready: {backend_detail}")

        proxy_timeout = max(int(args.timeout), 300) + 60
        ui_command = _launch_web_ui(
            pod, ui_container, args.app_image, args.host_port, args.max_upload_bytes,
            args.max_missing, proxy_timeout,
        )
        result = _run(ui_command)
        if result.returncode != 0:
            raise PodmanRuntimeError(
                f"UI container failed to start: {result.stdout.strip()[-2000:]}"
            )
        ui_ready, ui_detail = _wait_for_http_health(
            ui_container, WEB_UI_PORT, "/healthz", args.timeout,
        )
        if not ui_ready:
            raise PodmanRuntimeError(f"UI is not ready: {ui_detail}")
    except PodmanRuntimeError:
        _remove_pod(pod)
        raise

    return {
        "state": "running", "pod": pod, "ready": True,
        "model_variant": profile.variant, "backend": actual_backend,
        "fallback_reason": fallback_reason,
        "ui_url": f"http://127.0.0.1:{args.host_port}/", "host_port": args.host_port,
        "ports_published": {"ui": f"127.0.0.1:{args.host_port}", "backend": None, "vlm": None},
        "services": {
            "vlm": {"ready": True, "detail": vlm_detail},
            "backend": {"ready": True, "detail": backend_detail},
            "ui": {"ready": True, "detail": ui_detail},
        },
    }


def web_status(args: argparse.Namespace) -> dict[str, object]:
    pod = args.web_pod_name
    if not _exists("pod", pod):
        return {"state": "stopped", "pod": pod}
    pod_info = _inspect_pod(pod)
    if pod_info is None:
        return {"state": "error", "pod": pod, "detail": "pod inspect failed"}
    if _pod_labels(pod_info).get(MANAGED_POD_LABEL) != MANAGED_POD_VALUE:
        return {"state": "unmanaged", "pod": pod,
                "detail": "pod is not managed by robo-anthro-score; no changes were made"}
    services = _web_ready_services(pod, 5)
    ready = all(service["ready"] for service in services.values())
    host_port = args.host_port
    return {
        "state": "running" if ready else "degraded",
        "pod": pod,
        "ready": ready,
        "services": services,
        "host_port": host_port,
        "ports_published": {"ui": f"127.0.0.1:{host_port}", "backend": None, "vlm": None},
    }


def web_stop(args: argparse.Namespace) -> dict[str, object]:
    pod = args.web_pod_name
    if not _exists("pod", pod):
        return {"state": "stopped", "pod": pod, "already_stopped": True}
    _require_managed_pod(pod)
    result = _run(["pod", "rm", "--force", pod])
    _require_success(result, f"stopping managed web pod {pod}")
    return {"state": "stopped", "pod": pod, "local_files_preserved": True}

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robo-vlm-podman",
        description="Управление локальным VLM/CLI pod в rootless Podman.",
    )
    parser.add_argument("--pod-name", default=DEFAULT_POD_NAME)
    parser.add_argument("--vlm-image", default=os.environ.get("ROBO_VLM_IMAGE", DEFAULT_VLM_IMAGE))
    subparsers = parser.add_subparsers(dest="command", required=True)

    start = subparsers.add_parser("start", help="проверить модели/GPU и запустить VLM pod")
    start.add_argument("--model-variant", choices=tuple(MODEL_PROFILES), default=DEFAULT_MODEL_VARIANT)
    start.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    start.add_argument("--models-dir", type=Path, default=DEFAULT_MODEL_DIR)
    start.add_argument("--timeout", type=int, default=DEFAULT_START_TIMEOUT_SECONDS)

    status = subparsers.add_parser("status", help="показать фактический backend и готовность")
    status.add_argument("--unused", action="store_true", help=argparse.SUPPRESS)

    stop = subparsers.add_parser("stop", help="остановить pod, сохранив локальные данные")
    stop.add_argument("--unused", action="store_true", help=argparse.SUPPRESS)

    analyze = subparsers.add_parser("analyze", help="проанализировать фото в уже запущенном pod")
    analyze.add_argument("--photo", required=True, type=Path)
    analyze.add_argument("--model-variant", choices=tuple(MODEL_PROFILES), default=None)
    analyze.add_argument("--language", choices=("ru", "en"), default="ru")
    analyze.add_argument("--app-image", default=os.environ.get("ROBO_APP_IMAGE", DEFAULT_APP_IMAGE))
    analyze.add_argument("--regression-artifact", type=Path, default=DEFAULT_REGRESSION_ARTIFACT)
    analyze.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    analyze.add_argument("--output-name")
    analyze.add_argument("--overwrite", action="store_true")
    analyze.add_argument("--max-missing", type=int, default=3)

    web = subparsers.add_parser("web", help="управление web-режимом UI + backend + VLM")
    web_sub = web.add_subparsers(dest="web_command", required=True)

    web_start = web_sub.add_parser("start", help="запустить web-pod одной командой")
    web_start.add_argument("--web-pod-name", default=DEFAULT_WEB_POD_NAME)
    web_start.add_argument("--model-variant", choices=tuple(MODEL_PROFILES), default=DEFAULT_MODEL_VARIANT)
    web_start.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    web_start.add_argument("--models-dir", type=Path, default=DEFAULT_MODEL_DIR)
    web_start.add_argument("--timeout", type=int, default=DEFAULT_START_TIMEOUT_SECONDS)
    web_start.add_argument("--host-port", type=int, default=DEFAULT_WEB_HOST_PORT)
    web_start.add_argument("--app-image", default=os.environ.get("ROBO_APP_IMAGE", DEFAULT_APP_IMAGE))
    web_start.add_argument("--regression-artifact", type=Path, default=DEFAULT_REGRESSION_ARTIFACT)
    web_start.add_argument("--max-upload-bytes", type=int, default=DEFAULT_WEB_MAX_UPLOAD_BYTES)
    web_start.add_argument("--max-missing", type=int, default=3)
    web_start.add_argument("--language", choices=("ru", "en"), default="ru")

    web_status = web_sub.add_parser("status", help="показать готовность UI, backend и VLM")
    web_status.add_argument("--web-pod-name", default=DEFAULT_WEB_POD_NAME)
    web_status.add_argument("--host-port", type=int, default=DEFAULT_WEB_HOST_PORT)

    web_stop = web_sub.add_parser("stop", help="остановить web-pod, сохранив локальные файлы")
    web_stop.add_argument("--web-pod-name", default=DEFAULT_WEB_POD_NAME)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _require_rootless()
        if args.command == "start":
            result = start_service(args)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "status":
            print(json.dumps(service_status(args), ensure_ascii=False, indent=2))
        elif args.command == "stop":
            print(json.dumps(stop_service(args), ensure_ascii=False, indent=2))
        elif args.command == "analyze":
            output = analyze_photo(args)
            print(output, end="" if output.endswith("\n") else "\n")
        elif args.command == "web":
            if args.web_command == "start":
                print(json.dumps(web_start(args), ensure_ascii=False, indent=2))
            elif args.web_command == "status":
                print(json.dumps(web_status(args), ensure_ascii=False, indent=2))
            elif args.web_command == "stop":
                print(json.dumps(web_stop(args), ensure_ascii=False, indent=2))
            else:
                raise AssertionError(f"unhandled web command: {args.web_command}")
        else:
            raise AssertionError(f"unhandled command: {args.command}")
    except (PodmanRuntimeError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
