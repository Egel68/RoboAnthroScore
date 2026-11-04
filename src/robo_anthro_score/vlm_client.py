"""Client for the local llama.cpp OpenAI-compatible vision endpoint."""
from __future__ import annotations

import base64
import copy
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .vlm_input import read_supported_image
from .vlm_rubric import CRITERION_CODES, RUBRIC_STATUS, RUBRIC_VERSION, format_rubric

DEFAULT_ENDPOINT: Final = "http://127.0.0.1:9931"
DEFAULT_MODEL_VARIANT: Final = "3b"
DEFAULT_SEED: Final = 20261101
DEFAULT_TIMEOUT_SECONDS: Final = 300.0
MAX_OUTPUT_TOKENS: Final = 2048
SUPPORTED_LANGUAGES: Final = {"ru": "Russian", "en": "English"}
SUPPORTED_BACKENDS: Final = {"cpu", "cuda"}


@dataclass(frozen=True, slots=True)
class VLMModelProfile:
    """Pinned local GGUF files for one explicitly selected model size."""

    variant: str
    alias: str
    model_filename: str
    mmproj_filename: str
    quantization: str = "Q4_K_M"
    mmproj_quantization: str = "Q8_0"
    estimated_cpu_peak_mib: int = 3800


MODEL_PROFILES: Final = {
    "3b": VLMModelProfile(
        variant="3b",
        alias="qwen2.5-vl-3b-instruct",
        model_filename="Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        mmproj_filename="mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
    ),
    "7b": VLMModelProfile(
        variant="7b",
        alias="qwen2.5-vl-7b-instruct",
        model_filename="Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        mmproj_filename="mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
        estimated_cpu_peak_mib=8000,
    ),
}
DEFAULT_MODEL: Final = MODEL_PROFILES[DEFAULT_MODEL_VARIANT].alias
MEMORY_ERROR_MARKERS: Final = (
    "out of memory", "not enough memory", "insufficient memory", "failed to allocate",
    "unable to allocate", "cannot allocate", "memory allocation failed", "std::bad_alloc",
    "bad_alloc", "memory exhausted",
)


def get_model_profile(variant: str) -> VLMModelProfile:
    """Resolve a supported profile; never substitute another model size."""
    try:
        return MODEL_PROFILES[variant.casefold()]
    except (AttributeError, KeyError) as exc:
        supported = ", ".join(MODEL_PROFILES)
        raise ValueError(f"model_variant must be one of: {supported}") from exc


def _available_memory_description() -> str:
    """Best-effort memory availability from the process cgroup or Linux host."""
    cgroup_pairs = (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
         Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    )
    for limit_path, current_path in cgroup_pairs:
        try:
            raw_limit = limit_path.read_text(encoding="ascii").strip()
            if raw_limit == "max":
                continue
            limit = int(raw_limit)
            current = int(current_path.read_text(encoding="ascii").strip())
            if 0 < limit < 1 << 60:
                available = max(0, limit - current)
                return (f"available analysis-container cgroup memory: {available / 2**30:.2f} GiB "
                        f"(limit {limit / 2**30:.2f} GiB, current {current / 2**30:.2f} GiB)")
        except (OSError, ValueError):
            continue

    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                available_kib = int(line.split()[1])
                return f"host MemAvailable: {available_kib / 2**20:.2f} GiB"
    except (OSError, ValueError, IndexError):
        pass
    return "available memory is not exposed to the VLM client"


def _reported_allocation(detail: str) -> str | None:
    pattern = re.compile(
        r"(?:allocate(?:d)?|allocation|need|requires?)\D{0,32}"
        r"(\d+(?:[.,]\d+)?)\s*(bytes?|b|kib|kb|mib|mb|gib|gb)\b",
        re.IGNORECASE,
    )
    match = pattern.search(detail)
    if not match:
        return None
    amount = float(match.group(1).replace(",", "."))
    unit = match.group(2).casefold()
    multiplier = {
        "b": 1, "byte": 1, "bytes": 1,
        "kib": 1024, "kb": 1000,
        "mib": 1024**2, "mb": 1000**2,
        "gib": 1024**3, "gb": 1000**3,
    }[unit]
    return f"server-reported allocation: {amount * multiplier / 2**30:.2f} GiB"


def _memory_error_message(detail: str, profile: VLMModelProfile) -> str:
    required = _reported_allocation(detail)
    if required is None and profile.variant == "3b":
        required = (
            "exact requirement not reported; the Qwen2.5-VL-3B Q4_K_M + Q8_0 setup "
            "previously measured about 3.8 GB peak RAM on CPU"
        )
    elif required is None and profile.variant == "7b":
        required = (
            "exact requirement not reported; Qwen2.5-VL-7B Q4_K_M plus Q8_0 mmproj "
            "has about 6.03 GB of weight files before runtime and context overhead"
        )
    elif required is None:
        required = "required allocation not reported by the VLM server"
    return (
        f"VLM memory allocation failed ({required}; {_available_memory_description()}). "
        "Try a smaller model or quantization, or reduce image resolution/context size. "
        "No analysis result was produced."
    )


def _response_schema() -> dict[str, Any]:
    item_schema = {
        "type": "object",
        "properties": {
            "score": {
                "anyOf": [
                    {"type": "integer", "minimum": 0, "maximum": 7},
                    {"type": "null"},
                ]
            },
            "evidence": {"type": "string", "minLength": 1},
        },
        "required": ["score", "evidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {code: copy.deepcopy(item_schema) for code in CRITERION_CODES},
        "required": list(CRITERION_CODES),
        "additionalProperties": False,
    }


class VLMClientError(RuntimeError):
    """The local VLM endpoint did not return a usable chat completion."""


class VLMUnavailableError(VLMClientError):
    """The local model service is stopped, unreachable, or not ready."""


class VLMMemoryError(VLMClientError):
    """The model server reported an out-of-memory condition."""


@dataclass(frozen=True, slots=True)
class VLMResponse:
    """Raw constrained model response and provenance kept outside its 18-key JSON."""

    content: str
    model: str
    language: str
    model_variant: str = DEFAULT_MODEL_VARIANT
    server_model: str | None = None
    quantization: str = "Q4_K_M"
    mmproj_quantization: str = "Q8_0"
    backend: str = "cpu"
    device: str | None = None
    fallback_reason: str | None = None
    rubric_version: str = RUBRIC_VERSION
    rubric_status: str = RUBRIC_STATUS

    def metadata(self) -> dict[str, str]:
        """Return runtime provenance without changing the raw criteria object."""
        metadata = {
            "model": self.model,
            "model_variant": self.model_variant,
            "quantization": self.quantization,
            "mmproj_quantization": self.mmproj_quantization,
            "backend": self.backend,
            "language": self.language,
            "rubric_version": self.rubric_version,
            "rubric_status": self.rubric_status,
        }
        if self.server_model and self.server_model != self.model:
            metadata["server_model"] = self.server_model
        if self.device:
            metadata["device"] = self.device
        if self.fallback_reason:
            metadata["fallback_reason"] = self.fallback_reason
        return metadata


class VLMClient:
    """Send a photo and the provisional rubric to a loopback llama-server."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        seed: int = DEFAULT_SEED,
        *,
        model_variant: str | None = None,
        backend: str | None = None,
        device: str | None = None,
        fallback_reason: str | None = None,
    ) -> None:
        parsed = urlparse(endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("VLM endpoint must be local HTTP on loopback; external services are not allowed")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        selected_variant = model_variant or os.environ.get("ROBO_VLM_MODEL_VARIANT", DEFAULT_MODEL_VARIANT)
        profile = get_model_profile(selected_variant.strip().casefold())
        selected_backend = (backend or os.environ.get("ROBO_VLM_BACKEND", "cpu")).strip().casefold()
        if selected_backend not in SUPPORTED_BACKENDS:
            raise ValueError("backend metadata must be the actual runtime backend: 'cpu' or 'cuda'")
        selected_device = device or os.environ.get("ROBO_VLM_DEVICE")
        if selected_device is not None:
            selected_device = selected_device.strip().upper() or None
        if selected_device and (selected_backend != "cuda" or not re.fullmatch(r"CUDA\d+", selected_device)):
            raise ValueError("device metadata must be CUDA0, CUDA1, etc. and is valid only for backend=cuda")
        selected_fallback_reason = fallback_reason
        if selected_fallback_reason is None:
            selected_fallback_reason = os.environ.get("ROBO_VLM_FALLBACK_REASON")
        if selected_fallback_reason is not None:
            selected_fallback_reason = selected_fallback_reason.strip() or None
        if selected_fallback_reason and selected_backend != "cpu":
            raise ValueError("fallback_reason is valid only when the actual backend is CPU")

        self.endpoint = endpoint.rstrip("/") + "/v1/chat/completions"
        self.profile = profile
        self.model = model or profile.alias
        self.backend = selected_backend
        self.device = selected_device
        self.fallback_reason = selected_fallback_reason
        self.timeout = float(timeout)
        self.seed = int(seed)

    @staticmethod
    def _system_prompt(language: str) -> str:
        evidence_language = SUPPORTED_LANGUAGES[language]
        return (
            "You assess only the visible design of a robot in the attached image using the supplied draft rubric. "
            "The scale is provisional and has not been validated against the original expert questionnaire. "
            "Use only details visible in the image; do not infer hidden properties. "
            "For D01-D03, assess the robot's stylized design only, never a real person's identity; "
            "for D02, never name or infer a real-world racial or ethnic group. "
            "Each evidence value must be one short sentence describing visible cues, not reasoning. "
            f"Write every evidence value only in {evidence_language}. "
            + ("Use Cyrillic script only." if language == "ru" else "Use Latin script only.")
            + " Do not mix in any third language or script."
        )

    @staticmethod
    def _user_prompt(language: str) -> str:
        return (
            f"Apply rubric {RUBRIC_VERSION} (status: {RUBRIC_STATUS}) below to the attached robot image. "
            "Return the exact 18-key JSON object required by the response schema.\n\n"
            f"{format_rubric(language)}"
        )

    def _payload(self, photo_path: Path, language: str, retry_feedback: bool = False) -> dict[str, Any]:
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError("language must be 'ru' or 'en'")
        image_bytes, media_type = read_supported_image(photo_path)
        image_data = base64.b64encode(image_bytes).decode("ascii")
        user_prompt = self._user_prompt(language)
        if retry_feedback:
            script = "Cyrillic" if language == "ru" else "Latin"
            user_prompt += (
                "\n\nThe previous response failed strict schema validation. "
                "Regenerate the complete 18-criterion object, match every required field and value type, "
                f"write every evidence sentence only in {SUPPORTED_LANGUAGES[language]} using {script} script, "
                "and return no commentary. Do not use any third language or script."
            )
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._system_prompt(language)},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{image_data}"},
                        },
                    ],
                },
            ],
            "temperature": 0,
            "seed": self.seed,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "robot_anthropomorphism_criteria",
                    "strict": True,
                    "schema": _response_schema(),
                },
            },
        }

    def extract(
        self,
        photo_path: str | Path,
        language: str = "ru",
        retry_feedback: bool = False,
    ) -> VLMResponse:
        """Request constrained criteria JSON; parsing/validation is a separate step."""
        path = Path(photo_path)
        payload = self._payload(path, language, retry_feedback=retry_feedback)
        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                response_body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if any(marker in detail.casefold() for marker in MEMORY_ERROR_MARKERS):
                raise VLMMemoryError(_memory_error_message(detail, self.profile)) from exc
            if exc.code in {502, 503, 504}:
                raise VLMUnavailableError(
                    f"Local VLM service is unavailable or not ready (HTTP {exc.code}). "
                    "Start the Podman pod and wait for its health check; no analysis result was produced."
                ) from exc
            raise VLMClientError(f"VLM endpoint returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise VLMUnavailableError(
                f"Local VLM service is unavailable or timed out at {self.endpoint}: {exc}. "
                "Start the Podman pod and wait for its health check; no analysis result was produced."
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise VLMClientError("VLM endpoint returned invalid JSON") from exc

        try:
            content = response_body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise VLMClientError("VLM response is missing choices[0].message.content") from exc
        if not isinstance(content, str):
            raise VLMClientError("VLM response content must be a JSON string")
        return VLMResponse(
            content=content,
            model=self.model,
            language=language,
            model_variant=self.profile.variant,
            server_model=str(response_body["model"]) if response_body.get("model") else None,
            quantization=self.profile.quantization,
            mmproj_quantization=self.profile.mmproj_quantization,
            backend=self.backend,
            device=self.device,
            fallback_reason=self.fallback_reason,
        )
