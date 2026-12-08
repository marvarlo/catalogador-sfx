"""Configuración centralizada y sistema de logging para SFX Catalog Intelligence."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
BACKUP_DIR: Path = DATA_DIR / "backups"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

DEFAULT_DB_PATH: Path = DATA_DIR / "sfx.db"
DEFAULT_JSON_PATH: Path = DATA_DIR / "catalog.json"
DEFAULT_LIBRARY_PATH: Path = Path(r"E:\IA\THE_ULTIMATE_SOUND_FX_BUNDLE")
DEFAULT_UPLOAD_ROOT: Path = Path(r"E:\IA\SFX")

LLM_BASE_URL: str = "http://localhost:13305/v1"
DEFAULT_LLM_MODEL: str = "gemma4-it-e4b-FLM"
FALLBACK_LLM_MODEL: str = "gemma4-it-12b-FLM"

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".flac", ".aiff", ".aif"}
)


def ensure_directories() -> None:
    """Garantiza que las carpetas requeridas por el proyecto existan."""
    for directory in (DATA_DIR, BACKUP_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(name: str = "sfx_catalog", level: int = logging.INFO) -> logging.Logger:
    """Configura y devuelve un logger con salida a archivo y consola."""
    ensure_directories()
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        log_file = LOGS_DIR / "sfx_catalog.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger

