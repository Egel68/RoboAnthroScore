"""Internal FastAPI backend: one photo in, the existing analysis contract out."""
from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import uvicorn
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from ..photo_analysis import analyze_photo
from ..regression import MissingScoreLimitError
from ..regression_artifacts import RegressionArtifactError, load_regression_model
from ..vlm_client import (
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL_VARIANT,
    DEFAULT_SEED,
    VLMClient,
    VLMClientError,
)
from ..vlm_input import VLMInputError, read_supported_image
from ..vlm_validation import VLMResponseValidationError

LOGGER = logging.getLogger("robo_anthro_score.web.backend")
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_MISSING = 3
DEFAULT_BACKEND_PORT = 8001
DEFAULT_ARTIFACT = Path("results/regression/primary-ridge-18.joblib")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
CHUNK_SIZE = 1024 * 1024
TEMP_PREFIX = "robo-web-upload-"


class UploadTooLarge(Exception):
    """The uploaded body exceeds the configured limit."""


@dataclass(frozen=True, slots=True)
class BackendSettings:
    """Runtime configuration for the internal analysis service."""

    artifact_path: Path = DEFAULT_ARTIFACT
    vlm_endpoint: str = DEFAULT_ENDPOINT
    model_variant: str = DEFAULT_MODEL_VARIANT
    vlm_seed: int = DEFAULT_SEED
    language: str = "ru"
    max_missing: int = DEFAULT_MAX_MISSING
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    service_name: str = "backend"


def settings_from_env() -> BackendSettings:
    """Build backend settings from documented environment variables."""
    return BackendSettings(
        artifact_path=Path(os.environ.get("ROBO_REGRESSION_ARTIFACT", DEFAULT_ARTIFACT)),
        vlm_endpoint=os.environ.get("ROBO_VLM_ENDPOINT", DEFAULT_ENDPOINT),
        model_variant=os.environ.get("ROBO_VLM_MODEL_VARIANT", DEFAULT_MODEL_VARIANT),
        vlm_seed=int(os.environ.get("ROBO_VLM_SEED", DEFAULT_SEED)),
        language=os.environ.get("ROBO_WEB_LANGUAGE", "ru"),
        max_missing=int(os.environ.get("ROBO_WEB_MAX_MISSING", DEFAULT_MAX_MISSING)),
        max_upload_bytes=int(os.environ.get("ROBO_WEB_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)),
    )


def sniff_suffix(data: bytes) -> str | None:
    """Derive the extension from magic bytes; the uploaded filename is never trusted."""
    if data.startswith(PNG_MAGIC):
        return ".png"
    if data.startswith(JPEG_MAGIC):
        return ".jpg"
    return None


@contextlib.contextmanager
def temporary_photo(data: bytes, suffix: str) -> Iterator[Path]:
    """Write bytes to a private random path and always remove the directory."""
    directory = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX))
    try:
        path = directory / f"{uuid.uuid4().hex}{suffix}"
        path.write_bytes(data)
        yield path
    finally:
        shutil.rmtree(directory, ignore_errors=True)


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise UploadTooLarge
        chunks.append(chunk)
    return b"".join(chunks)


def _error(code: str, message: str, status_code: int) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status_code)


def _artifact_summary(metadata: dict[str, Any], settings: BackendSettings) -> dict[str, Any]:
    metrics = metadata["metrics"]["leave_one_robot_out"]
    return {
        "model_version": metadata["model_version"],
        "feature_set": metadata["feature_set"],
        "validation_mae": metrics["mae"],
        "validation_r2": metrics["r2"],
        "max_upload_bytes": settings.max_upload_bytes,
        "max_missing": settings.max_missing,
    }


def create_app(
    settings: BackendSettings | None = None,
    *,
    model: Any | None = None,
    metadata: dict[str, Any] | None = None,
    vlm_client_factory: Callable[[], Any] | None = None,
) -> FastAPI:
    """Build the internal API; readiness fails without a compatible local artifact."""
    settings = settings or settings_from_env()
    artifact_error: str | None = None
    if model is None or metadata is None:
        try:
            model, metadata = load_regression_model(settings.artifact_path)
        except (FileNotFoundError, RegressionArtifactError, OSError) as exc:
            artifact_error = str(exc)
    client_factory = vlm_client_factory or (lambda: VLMClient(
        endpoint=settings.vlm_endpoint,
        model_variant=settings.model_variant,
        seed=settings.vlm_seed,
    ))
    lock = threading.Lock()

    app = FastAPI(title="robo-anthro backend", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.artifact_error = artifact_error
    app.state.metadata = metadata
    app.state.analysis_lock = lock

    def _analyze_sync(photo_path: Path) -> dict[str, object]:
        return analyze_photo(
            photo_path,
            regression_model=model,
            regression_metadata=metadata,
            vlm_client=client_factory(),
            language=settings.language,
            max_missing=settings.max_missing,
        )

    @app.get("/healthz")
    async def healthz(request: Request) -> JSONResponse:
        if request.app.state.artifact_error:
            return JSONResponse(
                {
                    "status": "error",
                    "service": settings.service_name,
                    "detail": request.app.state.artifact_error,
                },
                status_code=503,
            )
        return JSONResponse({
            "status": "ok",
            "service": settings.service_name,
            "artifact": _artifact_summary(request.app.state.metadata, settings),
            "vlm_endpoint": settings.vlm_endpoint,
            "busy": lock.locked(),
        })

    @app.post("/api/v1/analyze")
    async def analyze(request: Request, photo: UploadFile = File(...)) -> JSONResponse:
        if request.app.state.artifact_error:
            return _error(
                "artifact_unavailable",
                "Регрессионный артефакт недоступен или несовместим; анализ невозможен.",
                503,
            )
        if not lock.acquire(blocking=False):
            return _error("busy", "Уже выполняется другой анализ. Повторите запрос позже.", 409)
        try:
            try:
                data = await _read_limited(photo, settings.max_upload_bytes)
            except UploadTooLarge:
                return _error(
                    "too_large",
                    f"Файл превышает допустимый размер {settings.max_upload_bytes} байт.",
                    413,
                )
            if not data:
                return _error("invalid_upload", "Загруженный файл пуст.", 400)
            suffix = sniff_suffix(data)
            if suffix is None:
                return _error(
                    "invalid_upload",
                    "Поддерживаются только изображения PNG и JPEG.",
                    400,
                )
            try:
                with temporary_photo(data, suffix) as path:
                    read_supported_image(path)
                    result = await run_in_threadpool(_analyze_sync, path)
            except VLMInputError as exc:
                return _error("invalid_upload", f"Файл повреждён или не является PNG/JPEG: {exc}", 400)
            except VLMClientError:
                return _error(
                    "vlm_unavailable",
                    "Локальная VLM недоступна или вернула ошибку; результат не сформирован.",
                    502,
                )
            except VLMResponseValidationError:
                return _error(
                    "invalid_vlm_response",
                    "Ответ VLM не прошёл проверку; процент не рассчитан.",
                    502,
                )
            except MissingScoreLimitError as exc:
                return _error(
                    "too_many_missing",
                    f"Слишком много пропущенных оценок: {exc}. Процент не рассчитан.",
                    422,
                )
            except RegressionArtifactError:
                return _error(
                    "artifact_unavailable",
                    "Регрессионный артефакт несовместим; анализ невозможен.",
                    503,
                )
            except Exception:  # noqa: BLE001 - never leak internals or partial results
                LOGGER.exception("Unexpected analysis failure")
                return _error(
                    "internal_error",
                    "Внутренняя ошибка анализа. Результат не сформирован; повторите позже.",
                    500,
                )
            return JSONResponse(result)
        finally:
            await photo.close()
            lock.release()

    return app


def main() -> None:
    port = int(os.environ.get("ROBO_BACKEND_PORT", DEFAULT_BACKEND_PORT))
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
