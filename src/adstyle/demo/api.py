"""HTTP REST boundary for the web frontend (M4KE-boaz/Front).

Thin wrapper around ``DemoService``. Same security rules as the Gradio app:
model/index paths come only from operator config, references are chosen by
rank index (never by client path), uploads are re-validated server-side, and
the raw gallery folder is never exposed (previews are re-encoded copies).
Single-user localhost tool: there is no authentication.
"""

from collections import OrderedDict
from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import re
import threading
import uuid

from PIL import Image

from adstyle.demo.service import DemoError, DemoService, SearchSession, load_upload
from adstyle.generation.types import CanvasConfig, GenerationError, GenerationOptions

MAX_UPLOAD_BYTES = 20 * 1024**2
MAX_SESSIONS = 64
LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"
RUN_ID = re.compile(r"^(CPU_MOCK|REAL)-[0-9a-f]{32}$")
# Operator-chosen defaults for clients that do not send these fields (e.g. the current Front).
# Unset = off/default, so behaviour only changes when the server is started with them.
DEFAULT_REFERENCE_CLEANING = os.environ.get("ADSTYLE_REFERENCE_CLEANING", "off")
DEFAULT_PROMPT_PRESET = os.environ.get("ADSTYLE_PROMPT_PRESET", "default")
if DEFAULT_REFERENCE_CLEANING not in ("off", "sd", "blur", "crop"):
    raise ValueError("ADSTYLE_REFERENCE_CLEANING must be off, sd, blur or crop")
if DEFAULT_PROMPT_PRESET not in ("default", "enhance", "clean_neg", "ad"):
    raise ValueError("ADSTYLE_PROMPT_PRESET must be default, enhance, clean_neg or ad")
# Only these generated files may be served from a run directory.
OUTPUT_FILES = {
    "result.png",
    "CPU_MOCK_preview.png",
    "metadata.json",
    "foreground.png",
    "keep_mask.png",
    "repaint_mask.png",
    "canvas.png",
    "background.png",
    "selected_reference.png",
    "cleaned_reference.png",
    "reference_clean_mask.png",
}


class SessionStore:
    """Server-side SearchSession storage; clients only ever see opaque ids."""

    def __init__(self, limit=MAX_SESSIONS):
        self._items = OrderedDict()
        self._limit = limit
        self._lock = threading.Lock()

    def put(self, session):
        sid = uuid.uuid4().hex
        with self._lock:
            self._items[sid] = session
            while len(self._items) > self._limit:
                self._items.popitem(last=False)
        return sid

    def get(self, sid):
        with self._lock:
            session = self._items.get(sid or "")
            if session is not None:
                self._items.move_to_end(sid)
        if session is None:
            raise DemoError("검색 세션이 만료되었습니다. 다시 검색하세요.")
        return session

    def clear(self):
        with self._lock:
            self._items.clear()


@dataclass(frozen=True)
class ApiSettings:
    allow_origins: tuple[str, ...] = ()
    allow_local_origins: bool = True
    front_dir: Path | None = None


def _status_payload(service):
    version = service.active_version
    return {
        "mock": service.config.mock,
        "readiness": service.readiness(),
        "versions": [{"label": l, "name": n} for l, n in service.versions()],
        "active_version": version.name if version else None,
        "translation": service._translator is not None,
        "limits": {
            "max_upload_mb": MAX_UPLOAD_BYTES // 1024**2,
            "max_query_chars": 1000,
            "steps": [1, 50],
            "default_steps": 20,
            "default_seed": 42,
        },
        "warning": "참조 제품/문구가 결과에 복사될 수 있습니다.",
        "defaults": {
            "reference_cleaning": DEFAULT_REFERENCE_CLEANING,
            "prompt_preset": DEFAULT_PROMPT_PRESET,
        },
    }


def _finite(name, value, lo, hi):
    if not math.isfinite(value) or not lo <= value <= hi:
        raise DemoError(f"{name}는 {lo}~{hi} 범위여야 합니다.")
    return value


def create_api(service: DemoService, settings: ApiSettings = ApiSettings()):
    from fastapi import FastAPI, File, Form, Request, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    app = FastAPI(title="CLIP-AdStyle API", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allow_origins),
        allow_origin_regex=LOCAL_ORIGIN_REGEX if settings.allow_local_origins else None,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    sessions = SessionStore()
    upload_dir = Path(service.config.upload_dir)
    output_root = Path(service.config.output_dir).resolve()

    @app.exception_handler(DemoError)
    @app.exception_handler(GenerationError)
    async def demo_error(_request: Request, exc: Exception):
        return JSONResponse(status_code=400, content={"error": str(exc)})

    class SearchBody(BaseModel):
        query: str

    class VersionBody(BaseModel):
        name: str

    def save_upload(upload: UploadFile | None, *, required: bool):
        """Stream to the trusted upload dir with a hard size cap, then reuse load_upload."""
        if upload is None or not upload.filename:
            if required:
                raise DemoError("제품 이미지 파일을 업로드하세요.")
            return None
        upload_dir.mkdir(parents=True, exist_ok=True)
        path = upload_dir / f"api-{uuid.uuid4().hex}"
        try:
            size = 0
            with path.open("wb") as fh:
                while chunk := upload.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise DemoError("이미지가 20 MB 제한을 초과했습니다.")
                    fh.write(chunk)
            return load_upload(path, [upload_dir])
        finally:
            path.unlink(missing_ok=True)

    def output_url(run_id, name):
        return f"/api/outputs/{run_id}/{name}"

    @app.get("/api/health")
    def health():
        return {"ok": True, "mock": service.config.mock}

    @app.get("/api/readiness")
    def readiness():
        return _status_payload(service)

    @app.post("/api/version")
    def set_version(body: VersionBody):
        chosen = service.set_version(body.name)
        sessions.clear()  # old sessions are bound to the previous index
        return {"active_version": chosen.name, "label": chosen.label}

    @app.post("/api/search")
    def search(body: SearchBody):
        session = service.search(body.query)
        sid = sessions.put(session)
        version = service.active_version
        return {
            "session_id": sid,
            "query": session.query,
            "source_query": session.source_query,
            "status": session.status,
            "version": session.version,
            "version_label": version.label if version else None,
            "hits": [
                {
                    "rank": h.rank,
                    "score": round(float(h.score), 4),
                    "image_id": h.image_id,
                    "thumbnail_url": f"/api/search/{sid}/reference/{i}",
                }
                for i, h in enumerate(session.hits)
            ],
        }

    @app.get("/api/search/{sid}/reference/{index}")
    def reference(sid: str, index: int):
        session = sessions.get(sid)
        image = service.reference_preview(session, index)  # validated + re-encoded copy
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=88)
        return Response(
            buf.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.post("/api/generate")
    def generate(
        product: UploadFile = File(...),
        mask: UploadFile | None = File(None),
        query: str = Form(...),
        session_id: str | None = Form(None),
        selected: int = Form(0),
        mode: str = Form("text_only"),
        steps: int = Form(20),
        seed: int = Form(42),
        adapter_scale: float = Form(0.6),
        product_scale: float = Form(0.65),
        center_x: float = Form(0.5),
        center_y: float = Form(0.5),
        fallback: bool = Form(False),
        enhance_prompt: bool = Form(False),
        feather_radius: float = Form(0.0),
        reference_cleaning: str = Form(DEFAULT_REFERENCE_CLEANING),
        prompt_preset: str = Form(DEFAULT_PROMPT_PRESET),
    ):
        if mode not in ("text_only", "reference"):
            raise DemoError("mode는 text_only 또는 reference여야 합니다.")
        if not 1 <= steps <= 50:
            raise DemoError("steps는 1~50 범위여야 합니다.")
        session: SearchSession | None = sessions.get(session_id) if session_id else None
        if mode == "reference" and session is None:
            raise DemoError("reference 생성은 먼저 검색하고 참조를 선택해야 합니다.")
        image = save_upload(product, required=True)
        user_mask = save_upload(mask, required=False)
        output = service.generate(
            image,
            query,
            session,
            selected,
            canvas=CanvasConfig(
                feather_radius=_finite("feather_radius", feather_radius, 0.0, 4.0),
                product_scale=_finite("product_scale", product_scale, 0.2, 0.8),
                center_xy=(
                    _finite("center_x", center_x, 0.25, 0.75),
                    _finite("center_y", center_y, 0.25, 0.75),
                ),
            ),
            options=GenerationOptions(
                mode=mode,
                steps=steps,
                seed=seed,
                adapter_scale=_finite("adapter_scale", adapter_scale, 0.0, 1.0),
                explicit_fallback=fallback,
                enhance_prompt=enhance_prompt,
                prompt_preset=prompt_preset,
            ),
            user_mask=user_mask.convert("L") if user_mask is not None else None,
            reference_cleaning=reference_cleaning,
        )
        run_id = output.directory.name
        meta = {**output.result.metadata, "status": output.result.status}
        return {
            "status": output.result.status,
            "message": output.message,
            "run_id": run_id,
            "effective_mode": meta.get("effective_mode"),
            "fallback_reason": meta.get("fallback_reason"),
            "result_url": output_url(run_id, output.image_file.name),
            "metadata_url": output_url(run_id, "metadata.json"),
            "foreground_url": output_url(run_id, "foreground.png"),
            "keep_mask_url": output_url(run_id, "keep_mask.png"),
            "repaint_mask_url": output_url(run_id, "repaint_mask.png"),
            "cleaned_reference_url": (
                output_url(run_id, "cleaned_reference.png")
                if (output.directory / "cleaned_reference.png").is_file()
                else None
            ),
            "metadata": meta,
        }

    @app.get("/api/outputs/{run_id}/{name}")
    def outputs(run_id: str, name: str):
        if not RUN_ID.fullmatch(run_id) or name not in OUTPUT_FILES:
            return JSONResponse(status_code=404, content={"error": "not found"})
        path = (output_root / run_id / name).resolve()
        if not path.is_relative_to(output_root) or not path.is_file():
            return JSONResponse(status_code=404, content={"error": "not found"})
        return FileResponse(path)

    @app.post("/api/release")
    def release():
        service.release()
        return {"ok": True}

    if settings.front_dir is not None:
        front = Path(settings.front_dir).resolve()
        if not (front / "m4ker_startpage.html").is_file():
            raise DemoError(f"Front 저장소가 아닙니다: {front}")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(front / "m4ker_startpage.html")

        app.mount("/", StaticFiles(directory=front, html=False), name="front")

    return app
