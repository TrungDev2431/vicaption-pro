"""Pydantic v2 request and response schemas for ViCaption-Pro FastAPI service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "2.0.0"
    device: str = "cpu"
    loaded_models: list[str] = Field(default_factory=list)
    available_models: list[str] = Field(default_factory=list)
    index_size: int = 0
    tts_enabled: bool = True
    vlm_lora_ready: bool = False


class CaptionResponse(BaseModel):
    model_id: str
    style: str
    caption: str
    tokens: list[str]
    token_heatmaps: list[list[list[float]]]
    log_prob: float
    clip_confidence: float
    latency_ms: float
    audio_base64: str | None = None
    audio_format: str | None = None
    cached: bool = False
    style_mode: str = "prefix_template"
    style_prompt: str = ""


class StyleInfo(BaseModel):
    style_id: str
    prompt_vi: str


class StylesResponse(BaseModel):
    styles: list[StyleInfo]
    vlm_lora_model_id: str = "vlm_lora"
    vlm_lora_ready: bool = False


class QualitativeSampleItem(BaseModel):
    rank: int
    image_id: str
    image_path: str | None = None
    domain: str
    cider_d: float
    clip_confidence: float
    prediction: str
    reference: str
    error_tags: list[str] = Field(default_factory=list)


class QualitativeResponse(BaseModel):
    model_name: str
    view: Literal["best", "worst"]
    num_samples: int
    error_category_counts: dict[str, int] = Field(default_factory=dict)
    available_models: list[str] = Field(default_factory=list)
    samples: list[QualitativeSampleItem] = Field(default_factory=list)


class ArenaModelResult(BaseModel):
    model_id: str
    label: str
    caption: str
    clip_confidence: float
    latency_ms: float
    params_count: int
    tokens: list[str]
    token_heatmaps: list[list[list[float]]]


class ArenaResponse(BaseModel):
    results: list[ArenaModelResult]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    top_k: int = Field(default=8, ge=1, le=50)
    mode: Literal["hybrid_rrf", "dense", "bm25"] = "hybrid_rrf"
    domain_filter: str | None = None


class SearchHit(BaseModel):
    image_id: str
    image_path: str
    rel_path: str
    domain: str
    generated_caption: str
    score: float
    mode: str
    dense_score: float | None = None
    bm25_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    hits: list[SearchHit]
    latency_ms: float


class BatchCaptionSummary(BaseModel):
    total_images: int
    model_id: str
    csv_preview: list[dict[str, str]]
    csv_content: str
