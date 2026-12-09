"""Readiness projection for the process-local inference adapter.

This module observes already-constructed model owners. It does not load models
or decide which capabilities should be enabled.
"""

from __future__ import annotations

from typing import Any

from llm.contracts import InferenceReadiness


def _model_status(**values: object) -> Any:
    """Return values validated by the shared readiness response model."""

    return values


def _capabilities(**values: bool) -> Any:
    """Return capability flags validated by the shared readiness model."""

    return values


def build_readiness(adapter: Any) -> InferenceReadiness:
    """Project loaded model state without mutating the local adapter."""

    visual_loaded = (
        adapter.visual_encoder is not None and adapter.visual_encoder.model is not None
    )
    text_loaded = (
        getattr(adapter, "text_encoder", None) is not None
        and getattr(adapter.text_encoder, "model", None) is not None
    )
    text_generator = getattr(adapter, "text_generator", None)
    text_generation_loaded = (
        text_generator is not None and getattr(text_generator, "model", None) is not None
    )
    enable_text_gen = getattr(adapter, "enable_text_generation", False)
    return InferenceReadiness(
        ready=(not adapter.enable_visual_embedding or visual_loaded)
        and (not getattr(adapter, "enable_text_embedding", False) or text_loaded)
        and (not enable_text_gen or text_generation_loaded),
        models={
            "visual_embedding": _model_status(
                enabled=adapter.enable_visual_embedding,
                loaded=visual_loaded,
                checkpoint=adapter.config.visual_embedding.model_name,
                revision=adapter.config.visual_embedding.revision,
            ),
            "caption_embedding": _model_status(
                enabled=getattr(adapter, "enable_text_embedding", False),
                loaded=text_loaded,
                checkpoint=adapter.config.caption_embedding.model_name,
                revision=adapter.config.caption_embedding.revision,
            ),
            "text_generation": _model_status(
                enabled=enable_text_gen,
                loaded=text_generation_loaded,
                checkpoint=(
                    adapter.config.text_generation.checkpoint
                    if hasattr(adapter.config, "text_generation")
                    else None
                ),
                revision=(
                    adapter.config.text_generation.revision
                    if hasattr(adapter.config, "text_generation")
                    else None
                ),
            ),
        },
        capabilities=_capabilities(
            embedding=text_loaded,
            structured_parsing=text_generation_loaded,
            image_embedding=visual_loaded,
        ),
    )
