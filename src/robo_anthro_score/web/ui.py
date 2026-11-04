"""Local same-origin UI: serves the page and proxies uploads to the internal backend."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from .backend import (
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_MAX_MISSING,
    UploadTooLarge,
    _read_limited,
)
from .render import render_error, render_idle, render_result

DEFAULT_BACKEND_URL = "http://127.0.0.1:8001"
DEFAULT_UI_PORT = 8080
DEFAULT_PROXY_TIMEOUT_SECONDS = 360.0
STATIC_DIR = Path(__file__).parent / "static"


@dataclass(frozen=True, slots=True)
class UISettings:
    """Runtime configuration for the browser-facing service."""

    backend_url: str = DEFAULT_BACKEND_URL
    host_port: int = DEFAULT_UI_PORT
    allowed_hosts: tuple[str, ...] = ()
    proxy_timeout_seconds: float = DEFAULT_PROXY_TIMEOUT_SECONDS
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    max_missing: int = DEFAULT_MAX_MISSING
    service_name: str = "ui"

    @property
    def hosts(self) -> tuple[str, ...]:
        if self.allowed_hosts:
            return tuple(host.casefold() for host in self.allowed_hosts)
        return (f"127.0.0.1:{self.host_port}", f"localhost:{self.host_port}")


def settings_from_env() -> UISettings:
    """Build UI settings from documented environment variables."""
    port = int(os.environ.get("ROBO_WEB_HOST_PORT", DEFAULT_UI_PORT))
    hosts = os.environ.get("ROBO_UI_ALLOWED_HOSTS", "")
    return UISettings(
        backend_url=os.environ.get("ROBO_BACKEND_URL", DEFAULT_BACKEND_URL),
        host_port=port,
        allowed_hosts=tuple(host.strip() for host in hosts.split(",") if host.strip()),
        proxy_timeout_seconds=float(os.environ.get(
            "ROBO_UI_PROXY_TIMEOUT_SECONDS", DEFAULT_PROXY_TIMEOUT_SECONDS,
        )),
        max_upload_bytes=int(os.environ.get("ROBO_WEB_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)),
        max_missing=int(os.environ.get("ROBO_WEB_MAX_MISSING", DEFAULT_MAX_MISSING)),
    )


def _same_origin(request: Request, settings: UISettings) -> None:
    """Reject requests whose Host or Origin is not the configured UI origin."""
    host = (request.headers.get("host") or "").strip().casefold()
    if host not in settings.hosts:
        raise HTTPException(status_code=403, detail="Запрос отклонён: неверный Host.")
    origin = (request.headers.get("origin") or "").strip()
    if origin:
        parsed = urlsplit(origin)
        netloc = parsed.netloc.casefold()
        if parsed.scheme not in {"http", "https"} or netloc not in settings.hosts:
            raise HTTPException(status_code=403, detail="Запрос отклонён: неверный Origin.")


def _proxy_to_backend(
    data: bytes, content_type: str, settings: UISettings,
) -> tuple[int, dict | None, str | None]:
    """Forward the upload to the internal API; never expose internal addresses to the browser."""
    try:
        with httpx.Client(timeout=httpx.Timeout(settings.proxy_timeout_seconds)) as client:
            response = client.post(
                f"{settings.backend_url}/api/v1/analyze",
                files={"photo": ("upload", data, content_type)},
            )
    except httpx.TimeoutException:
        return 504, None, "Истекло время ожидания анализа. Повторите запрос позже."
    except httpx.HTTPError:
        return 502, None, "Сервис анализа недоступен. Повторите запрос позже."
    try:
        payload = response.json()
    except ValueError:
        return 502, None, "Сервис анализа вернул некорректный ответ."
    message = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        message = str(payload["error"].get("message") or "Анализ не выполнен.")
    return response.status_code, (payload if isinstance(payload, dict) else None), message


def _error_payload(code: str, message: str) -> dict[str, object]:
    return {"error": {"code": code, "message": message}}


def create_ui_app(settings: UISettings | None = None) -> FastAPI:
    """Build the browser-facing app; backend/VLM addresses stay inside the pod."""
    settings = settings or settings_from_env()
    app = FastAPI(title="robo-anthro ui", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    index_html = index_html.replace(
        "__MAX_UPLOAD_MB__", str(max(1, settings.max_upload_bytes // (1024 * 1024))),
    ).replace("__IDLE__", render_idle())

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(index_html)

    @app.get("/static/app.js")
    async def app_js() -> HTMLResponse:
        return HTMLResponse(
            (STATIC_DIR / "app.js").read_text(encoding="utf-8"),
            media_type="text/javascript; charset=utf-8",
        )

    @app.get("/static/styles.css")
    async def styles() -> HTMLResponse:
        return HTMLResponse(
            (STATIC_DIR / "styles.css").read_text(encoding="utf-8"),
            media_type="text/css; charset=utf-8",
        )

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse({"status": "ok", "service": settings.service_name})

    async def _read_upload(request: Request, photo: UploadFile) -> bytes | None:
        _same_origin(request, settings)
        try:
            return await _read_limited(photo, settings.max_upload_bytes)
        except UploadTooLarge:
            return None

    @app.post("/api/analyze")
    async def analyze_api(request: Request, photo: UploadFile = File(...)) -> JSONResponse:
        data = await _read_upload(request, photo)
        await photo.close()
        if data is None:
            return JSONResponse(
                _error_payload("too_large", "Файл превышает допустимый размер."), status_code=413,
            )
        if not data:
            return JSONResponse(
                _error_payload("invalid_upload", "Загруженный файл пуст."), status_code=400,
            )
        status, payload, message = _proxy_to_backend(
            data, photo.content_type or "application/octet-stream", settings,
        )
        if status == 200 and payload is not None:
            return JSONResponse(payload)
        return JSONResponse(
            _error_payload("analysis_failed", message or "Анализ не выполнен."),
            status_code=status if 400 <= status < 600 else 502,
        )

    @app.post("/analyze", response_class=HTMLResponse)
    async def analyze_page(request: Request, photo: UploadFile = File(...)) -> HTMLResponse:
        data = await _read_upload(request, photo)
        await photo.close()
        if data is None:
            return HTMLResponse(
                render_error("Файл превышает допустимый размер."), status_code=413,
            )
        if not data:
            return HTMLResponse(render_error("Загруженный файл пуст."), status_code=400)
        status, payload, message = _proxy_to_backend(
            data, photo.content_type or "application/octet-stream", settings,
        )
        if status == 200 and payload is not None and "prediction" in payload:
            return HTMLResponse(render_result(payload))
        return HTMLResponse(
            render_error(message or "Анализ не выполнен.", status=status),
            status_code=status if 400 <= status < 600 else 502,
        )

    return app


def main() -> None:
    port = int(os.environ.get("ROBO_UI_PORT", DEFAULT_UI_PORT))
    uvicorn.run(create_ui_app(), host="0.0.0.0", port=port, log_level="warning")


if __name__ == "__main__":
    main()
