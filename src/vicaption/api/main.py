"""FastAPI application entrypoint for ViCaption-Pro v2.0."""

from __future__ import annotations

import base64
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from vicaption import __version__
from vicaption.api.schemas import (
    ArenaModelResult,
    ArenaResponse,
    BatchCaptionSummary,
    CaptionResponse,
    HealthResponse,
    QualitativeResponse,
    QualitativeSampleItem,
    SearchHit,
    SearchRequest,
    SearchResponse,
    StyleInfo,
    StylesResponse,
)
from vicaption.api.services import MODEL_LABELS, ViCaptionService, synthesize_speech_vi
from vicaption.models.vlm_lora_bridge import STYLE_PROMPTS
from vicaption.utils.logging_utils import get_logger
from vicaption.utils.security import (
    ALLOWED_TTS_VOICES,
    MAX_IMAGE_UPLOAD_BYTES,
    MAX_ZIP_UPLOAD_BYTES,
    UploadSecurityError,
    parse_cors_origins,
    read_upload_bounded,
    validate_and_load_image,
)

logger = get_logger("api")

_SERVICE: ViCaptionService | None = None


def get_service() -> ViCaptionService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = ViCaptionService(
            data_dir=os.environ.get("VICAPTION_DATA_DIR") or None,
            outputs_dir=os.environ.get("VICAPTION_OUTPUTS_DIR") or None,
            search_index_dir=os.environ.get("VICAPTION_SEARCH_INDEX_DIR") or None,
            reports_dir=os.environ.get("VICAPTION_REPORTS_DIR") or None,
            embedder_backend=os.environ.get("VICAPTION_EMBEDDER_BACKEND", "auto"),
            device=os.environ.get("VICAPTION_DEVICE", "auto"),
        )
    return _SERVICE


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = get_service()
    yield


app = FastAPI(
    title="ViCaption-Pro v2.0 API",
    version=__version__,
    description="Vietnamese Image Captioning, Exp-5 LoRA Multi-Style, XAI Grounding, Hybrid Cross-Modal Search, and TTS API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_origins(os.environ.get("VICAPTION_CORS_ORIGINS")),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next) -> Response:
    response: Response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=()")
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("Content-Security-Policy", "default-src 'none'")
    return response


async def _read_uploaded_image(upload_file: UploadFile) -> Image.Image:
    try:
        raw_bytes = await read_upload_bounded(upload_file, MAX_IMAGE_UPLOAD_BYTES)
        return validate_and_load_image(raw_bytes)
    except UploadSecurityError as exc:
        logger.warning("Rejected image upload (%d): %s", exc.status_code, exc.public_message)
        raise HTTPException(status_code=exc.status_code, detail=exc.public_message) from exc
    except Exception as exc:
        logger.warning("Unexpected error decoding uploaded image: %s", exc)
        raise HTTPException(status_code=400, detail="Invalid or corrupted image upload.") from exc


def _validate_model_and_style(model_id: str, style: str) -> None:
    if model_id not in MODEL_LABELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model_id. Allowed values: {', '.join(MODEL_LABELS.keys())}.",
        )
    if style not in STYLE_PROMPTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported style. Allowed values: {', '.join(STYLE_PROMPTS.keys())}.",
        )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    svc = get_service()
    return HealthResponse(
        status="ok",
        version=__version__,
        device=str(svc.device),
        loaded_models=svc.loaded_models(),
        available_models=svc.available_models(),
        index_size=len(svc.searcher.index),
        tts_enabled=os.environ.get("VICAPTION_ENABLE_TTS", "true").lower() not in {"0", "false", "no"},
        vlm_lora_ready=svc.has_vlm_adapter(),
    )


@app.get("/api/v1/styles", response_model=StylesResponse)
def list_styles() -> StylesResponse:
    svc = get_service()
    return StylesResponse(
        styles=[StyleInfo(**item) for item in svc.list_styles()],
        vlm_lora_model_id="vlm_lora",
        vlm_lora_ready=svc.has_vlm_adapter(),
    )


@app.get("/api/v1/qualitative", response_model=QualitativeResponse)
def get_qualitative(
    model_name: str | None = Query(default=None, max_length=120),
    view: Literal["best", "worst"] = Query(default="best"),
    limit: int = Query(default=20, ge=1, le=50),
) -> QualitativeResponse:
    svc = get_service()
    data = svc.get_qualitative_samples(model_name=model_name, view=view, limit=limit)
    return QualitativeResponse(
        model_name=str(data["model_name"]),
        view=view,
        num_samples=int(data["num_samples"]),
        error_category_counts=dict(data["error_category_counts"]),
        available_models=list(data["available_models"]),
        samples=[QualitativeSampleItem(**item) for item in data["samples"]],
    )


@app.post("/api/v1/caption", response_model=CaptionResponse)
async def caption_image(
    file: UploadFile = File(...),
    model_id: str = Form("lstm_attention"),
    style: str = Form("standard"),
    beam_size: int = Form(3),
    use_clip_rerank: bool = Form(True),
    rerank_beta: float = Form(0.35),
    with_tts: bool = Form(False),
    voice: str = Form("vi-VN-HoaiMyNeural"),
) -> CaptionResponse:
    _validate_model_and_style(model_id, style)
    if with_tts and voice not in ALLOWED_TTS_VOICES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported TTS voice. Allowed values: {', '.join(sorted(ALLOWED_TTS_VOICES))}.",
        )
    svc = get_service()
    img = await _read_uploaded_image(file)
    pred, cached = svc.predict_caption(
        image=img,
        model_id=model_id,
        style=style,
        beam_size=max(1, min(5, beam_size)),
        use_clip_rerank=use_clip_rerank,
        rerank_beta=max(0.0, min(1.0, rerank_beta)),
    )
    audio_b64 = None
    audio_fmt = None
    if with_tts:
        audio_bytes = await synthesize_speech_vi(pred.caption, voice=voice)
        if audio_bytes:
            audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
            audio_fmt = "mp3"
    is_vlm = model_id == "vlm_lora"
    if is_vlm:
        resolved_style_mode = (
            "vlm_lora_prompt" if svc.vlm_source() == "trained_lora" else "vlm_lora_offline_demo"
        )
    else:
        resolved_style_mode = "prefix_template"
    return CaptionResponse(
        model_id=pred.model_id,
        style=style,
        caption=pred.caption,
        tokens=pred.tokens,
        token_heatmaps=pred.token_heatmaps,
        log_prob=pred.log_prob,
        clip_confidence=pred.clip_confidence,
        latency_ms=pred.latency_ms,
        audio_base64=audio_b64,
        audio_format=audio_fmt,
        cached=cached,
        style_mode=resolved_style_mode,
        style_prompt=STYLE_PROMPTS.get(style, "") if is_vlm else "",
    )


@app.post("/api/v1/arena", response_model=ArenaResponse)
async def arena_compare(
    file: UploadFile = File(...),
    beam_size: int = Form(2),
) -> ArenaResponse:
    svc = get_service()
    img = await _read_uploaded_image(file)
    results = svc.run_arena(img, beam_size=max(1, min(5, beam_size)))
    return ArenaResponse(results=[ArenaModelResult(**r) for r in results])


@app.post("/api/v1/search", response_model=SearchResponse)
def search_by_text(payload: SearchRequest) -> SearchResponse:
    svc = get_service()
    hits, latency_ms = svc.search_text(
        query=payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        domain_filter=payload.domain_filter,
    )
    return SearchResponse(
        query=payload.query,
        mode=payload.mode,
        hits=[SearchHit(**h) for h in hits],
        latency_ms=latency_ms,
    )


@app.post("/api/v1/search-image", response_model=SearchResponse)
async def search_by_image(
    file: UploadFile = File(...),
    top_k: int = Form(8),
    domain_filter: str | None = Form(None, max_length=64),
) -> SearchResponse:
    svc = get_service()
    img = await _read_uploaded_image(file)
    hits, latency_ms = svc.search_image(img, top_k=max(1, min(50, top_k)), domain_filter=domain_filter)
    return SearchResponse(
        query="<image_query>",
        mode="image_cosine",
        hits=[SearchHit(**h) for h in hits],
        latency_ms=latency_ms,
    )


@app.post("/api/v1/batch-caption", response_model=BatchCaptionSummary)
async def batch_caption(
    file: UploadFile = File(...),
    model_id: str = Form("lstm_attention"),
    style: Literal["standard", "accessibility", "ecommerce_seo", "detailed"] = Form("ecommerce_seo"),
) -> BatchCaptionSummary:
    _validate_model_and_style(model_id, style)
    svc = get_service()
    try:
        raw = await read_upload_bounded(file, MAX_ZIP_UPLOAD_BYTES)
        total, preview, csv_text = svc.caption_zip_batch(raw, model_id=model_id, style=style)
    except UploadSecurityError as exc:
        logger.warning("Rejected ZIP batch upload (%d): %s", exc.status_code, exc.public_message)
        raise HTTPException(status_code=exc.status_code, detail=exc.public_message) from exc
    except Exception as exc:
        logger.warning("Unexpected error processing ZIP batch: %s", exc)
        raise HTTPException(status_code=400, detail="Invalid or unsafe ZIP batch archive.") from exc
    return BatchCaptionSummary(
        total_images=total,
        model_id=model_id,
        csv_preview=preview,
        csv_content=csv_text,
    )


def cli() -> None:
    import uvicorn

    uvicorn.run(
        "vicaption.api.main:app",
        host=os.environ.get("VICAPTION_API_HOST", "0.0.0.0"),
        port=int(os.environ.get("VICAPTION_API_PORT", "8000")),
        reload=False,
    )


if __name__ == "__main__":
    cli()
