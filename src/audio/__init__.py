"""Módulos de extracción de metadatos, análisis acústico y embeddings CLAP de archivos de audio."""

from src.audio.analyzer import AcousticFeatures, analyze_wav_file
from src.audio.clap_engine import CLAPEngine, load_wav_48k_mono, search_by_clap_similarity
from src.audio.metadata import extract_file_metadata, parse_ucs_filename, parse_wav_duration

__all__ = [
    "AcousticFeatures",
    "CLAPEngine",
    "analyze_wav_file",
    "extract_file_metadata",
    "load_wav_48k_mono",
    "parse_ucs_filename",
    "parse_wav_duration",
    "search_by_clap_similarity",
]

