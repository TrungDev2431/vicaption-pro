"""FastAPI application entrypoint for ViCaption-Pro v2.0."""

from __future__ import annotations

import base64
import io
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from vicaption import __version__
from vicaption.api.schemas import (
    ArenaResponse,
    BatchCaptionSummary,
    CaptionResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
)
from vicaption.api.services import ViCaptionService, synthesize_speech_vi

_SERVICE: ViCaptionService | None = None


def get_service() -> ViCaptionService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = ViCaptionService(
            data_dir=os.environ.get("VICAPTION_DATA_DIR", "data/demo_canonical"),
            outputs_dir=os.environ.get("VICAPTION_OUTPUTS_DIR", "outputs"),
            search_index_dir=os.environ.get("VICAPTION_SEARCH_INDEX_DIR", "data/demo_search_index"),
            embedder_backend=os.environ.get("VICAPTION_EMBEDDER_BACKEND", "lightweight_local"),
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
    description="Vietnamese Image Captioning, XAI Grounding, Hybrid Cross-Modal Search, and TTS API.",
    lifespan=lifespan,
)


def _read_uploaded_image(raw_bytes: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}") from exc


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
    svc = get_service()
    img = _read_uploaded_image(await file.read())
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
    )


@app.post("/api/v1/arena", response_model=ArenaResponse)
async def arena_compare(
    file: UploadFile = File(...),
    beam_size: int = Form(2),
) -> ArenaResponse:
    svc = get_service()
    img = _read_uploaded_image(await file.read())
    results = svc.run_arena(img, beam_size=max(1, min(5, beam_size)))
    return ArenaResponse(results=results)


@app.post("/api/v1/search", response_model=SearchResponse)
def search_by_text(payload: SearchRequest) -> SearchResponse:
    svc = get_service()
    hits, latency_ms = svc.search_text(
        query=payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        domain_filter=payload.domain_filter,
    )
    return SearchResponse(query=payload.query, mode=payload.mode, hits=hits, latency_ms=latency_ms)


@app.post("/api/v1/search-image", response_model=SearchResponse)
async def search_by_image(
    file: UploadFile = File(...),
    top_k: int = Form(8),
    domain_filter: str | None = Form(None),
) -> SearchResponse:
    svc = get_service()
    img = _read_uploaded_image(await file.read())
    hits, latency_ms = svc.search_image(img, top_k=max(1, min(50, top_k)), domain_filter=domain_filter)
    return SearchResponse(query="<image_query>", mode="image_cosine", hits=hits, latency_ms=latency_ms)


@app.post("/api/v1/batch-caption", response_model=BatchCaptionSummary)
async def batch_caption(
    file: UploadFile = File(...),
    model_id: str = Form("lstm_attention"),
    style: Literal["standard", "accessibility", "ecommerce_seo", "detailed"] = Form("ecommerce_seo"),
) -> BatchCaptionSummary:
    svc = get_service()
    raw = await file.read()
    try:
        total, preview, csv_text = svc.caption_zip_batch(raw, model_id=model_id, style=style)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid zip batch archive: {exc}") from exc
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
