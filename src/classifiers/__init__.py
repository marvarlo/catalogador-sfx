"""Clasificadores de efectos de sonido (basado en reglas de función sonora + LLM Gemma)."""

from src.classifiers.sfx_classifier import classify_by_rules, classify_catalog_with_gemma

__all__ = ["classify_by_rules", "classify_catalog_with_gemma"]

