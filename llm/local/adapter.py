"""Local model adapter used by the private inference service."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence, cast

import numpy as np
from PIL import Image
from hcmai.retrieval.embedding.pipeline import EmbeddingService
from llm.config import LLMServiceConfig
from llm.local.readiness import build_readiness


class LocalAdapter:
    """Tải và quản lý vòng đời của các mô hình Machine Learning chạy trên máy cục bộ (local).
    Cung cấp các API chuẩn hóa để Inference Service có thể gọi (Embedding, Chat).
    """

    def __init__(
        self,
        config: LLMServiceConfig,
        visual_encoder: Any | None = None,
        text_encoder: Any | None = None,
        text_generator: Any | None = None,
        *,
        enable_visual_embedding: bool = True,
        enable_text_embedding: bool = True,
        enable_text_generation: bool = False,
    ) -> None:
        self.config = config
        self.enable_visual_embedding = enable_visual_embedding
        self.enable_text_embedding = enable_text_embedding
        self.enable_text_generation = enable_text_generation

        self.visual_encoder = visual_encoder or (
            cast(Any, EmbeddingService.create_visual_adapter(config.visual_embedding))
            if enable_visual_embedding
            else None
        )
        self.text_encoder = text_encoder or (
            cast(Any, EmbeddingService.create_text_adapter(config.caption_embedding))
            if enable_text_embedding
            else None
        )
        self.text_generator = text_generator

    @classmethod
    def from_environment(cls) -> LocalAdapter:
        path = Path(os.getenv("HCMAI_LLM_CONFIG", "llm/config.yaml"))
        config = LLMServiceConfig.from_yaml(path)

        flags = _profile_flags()
        return cls(
            config,
            enable_visual_embedding=_env_bool("HCMAI_ENABLE_VISUAL_EMBEDDING", flags["visual_embedding"]),
            enable_text_embedding=_env_bool("HCMAI_ENABLE_TEXT_EMBEDDING", flags["text_embedding"]),
            enable_text_generation=_env_bool("HCMAI_ENABLE_TEXT_GENERATION", flags["text_generation"]),
        )

    def load(self) -> None:
        """Tải các mô hình vào bộ nhớ (RAM/VRAM) trong suốt vòng đời của service.
        Việc tải mô hình chỉ thực hiện khi gọi hàm này, không thực hiện lúc import module
        để tiết kiệm tài nguyên và khởi động ứng dụng nhanh hơn.
        """
        if self.visual_encoder is not None:
            self.visual_encoder._load_model()
        if self.text_encoder is not None:
            self.text_encoder._load_model()
        if self.text_generator is not None:
            self.text_generator.load()

    def generate_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        response_schema: dict[str, Any],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Generate text conforming to response_schema using the process-local text generator."""
        if self.text_generator is None:
            raise RuntimeError("text generation model is disabled")
        return self.text_generator.generate(
            messages,
            response_schema=response_schema,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        """Encode text with the hosted evidence embedding model."""
        if self.text_encoder is None:
            raise RuntimeError("text embedding model is disabled")
        return self.text_encoder.encode_text(list(texts))

    def embed_images(
        self,
        images: Sequence[Image.Image],
        *,
        source: str = "visual",
        item_ids: list[str] | None = None,
    ) -> np.ndarray:
        """Encode images into visual embedding vectors using the visual adapter."""
        if source != "visual":
            raise RuntimeError(f"image embedding does not support source {source!r}")
        if self.visual_encoder is None:
            raise RuntimeError("visual embedding model is disabled")
        if not hasattr(self.visual_encoder, "encode_images"):
            raise RuntimeError("visual encoder does not support image encoding")
        return self.visual_encoder.encode_images(list(images))

    def readiness(self) -> Any:
        """Report enabled capability readiness and checkpoint provenance."""

        return build_readiness(self)

    @staticmethod
    def boundary_scores(frames: np.ndarray, *, source: str) -> np.ndarray:
        """Reject retired local boundary scoring explicitly."""
        raise RuntimeError(f"local {source} boundary scoring was removed; use BTC keyframes")


def _profile_flags() -> dict[str, bool]:
    """Resolve safe defaults for the manual or core deployment."""

    profile = os.getenv("HCMAI_LLM_PROFILE", "manual").strip().lower()
    base = {
        "visual_embedding": False,
        "text_embedding": False,
        "text_generation": False,
    }
    if profile == "manual":
        return base
    if profile == "core":
        base.update(visual_embedding=True, text_embedding=True)
        return base
    raise ValueError("HCMAI_LLM_PROFILE must be one of: manual, core")


def _env_bool(name: str, default: bool = False) -> bool:
    """Read an explicit capability flag, defaulting hosted models to off.

    A service must opt into every model it owns. This prevents a narrowly
    configured process from loading unrelated embedding checkpoints
    during application startup.
    """
    value = os.getenv(name, str(default)).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false")
    return value == "true"
