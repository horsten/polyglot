"""Autoregressive translation inference package."""

from polyglot.inference.generator import (
    TranslationResult,
    Translator,
    detect_source_language,
    infer_target_language,
)

__all__ = [
    "TranslationResult",
    "Translator",
    "detect_source_language",
    "infer_target_language",
]
