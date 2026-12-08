"""Extracción rápida de metadatos de archivos de audio (UCS y estructuras de carpetas libres)."""

from __future__ import annotations

import math
import re
import struct
import subprocess
from pathlib import Path
from typing import Iterator

from src.config import SUPPORTED_AUDIO_EXTENSIONS, setup_logging
from src.database.db import SFXRecord

logger = setup_logging("sfx_catalog.audio.metadata")

# Prefijos estándar del sistema UCS (Universal Category System)
VALID_UCS_PREFIXES: tuple[str, ...] = (
    "AERO", "ALRM", "AMB", "ANML", "ARCH", "BELL", "BOAT", "BEEP", "BOOM",
    "CERM", "CHAIN", "CHEM", "CLOCK", "CLOTH", "COM", "COMM", "CREA", "CRWD",
    "DIRT", "DOOR", "DRAW", "DRON", "DSGN", "ELEC", "EQUIP", "EXPL", "FART",
    "FEET", "FGHT", "FIRE", "FOLY", "FOOD", "FX", "GISS", "GLAS", "GORE",
    "GUN", "HMN", "HORN", "ICE", "IMPT", "INSC", "LASR", "LETHR", "LIQ",
    "MACH", "MAG", "MECH", "METL", "MISC", "MONT", "MOVE", "MUSC", "NATR",
    "OBJ", "PAPR", "PLAS", "RAIN", "ROBT", "ROCK", "RUBR", "SCI", "SIRN",
    "SNOW", "SPRT", "SWSH", "SYN", "TECH", "THND", "TOOL", "TOY", "TRN",
    "UI", "VEH", "VOX", "WATR", "WEAP", "WHSH", "WIND", "WING", "WOOD", "ZIPR",
)

KNOWN_BUNDLE_VENDORS: frozenset[str] = frozenset(
    {
        "Soundbits",
        "Sound Ex Machina",
        "Sound FX Wizard",
        "Sound Sover",
        "Systematic Sound",
        "The Sound Tree Pack",
        "The Work Room Audio Post",
        "Ocular Sounds",
    }
)


def parse_wav_duration(file_path: Path) -> float:
    """Calcula la duración en segundos leyendo los chunks RIFF/WAVE sin cargar todo el audio."""
    try:
        with file_path.open("rb") as f:
            header = f.read(12)
            if len(header) < 12 or header[:4] not in (b"RIFF", b"RF64") or header[8:12] != b"WAVE":
                return 0.0

            byte_rate: int = 0
            data_size: int = 0

            while True:
                chunk_header = f.read(8)
                if len(chunk_header) < 8:
                    break
                chunk_id = chunk_header[:4]
                chunk_size = struct.unpack("<I", chunk_header[4:8])[0]

                if chunk_id == b"fmt ":
                    fmt_data = f.read(chunk_size)
                    if len(fmt_data) >= 12:
                        byte_rate = struct.unpack("<I", fmt_data[8:12])[0]
                    if chunk_size % 2 == 1:
                        f.seek(1, 1)
                elif chunk_id == b"data":
                    data_size = chunk_size
                    if byte_rate > 0:
                        break
                    f.seek(chunk_size + (chunk_size % 2), 1)
                else:
                    f.seek(chunk_size + (chunk_size % 2), 1)

            if byte_rate > 0 and data_size > 0:
                return round(data_size / byte_rate, 3)
    except OSError as exc:
        logger.warning("No se pudo leer cabecera WAV de %s: %s", file_path, exc)
    return 0.0


def parse_non_wav_duration(file_path: Path) -> float:
    """Obtiene la duración en segundos de archivos MP3/FLAC/AIFF mediante ffprobe local."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        val = proc.stdout.strip()
        if val:
            duration = float(val)
            if math.isfinite(duration) and duration > 0:
                return round(duration, 3)
    except Exception as exc:
        logger.warning("No se pudo obtener duración con ffprobe para %s: %s", file_path, exc)
    return 0.0


def parse_audio_duration(file_path: Path) -> float:
    """Calcula la duración de cualquier archivo de audio soportado."""
    if file_path.suffix.lower() == ".wav":
        dur = parse_wav_duration(file_path)
        if dur > 0.0:
            return dur
    return parse_non_wav_duration(file_path)


def is_valid_ucs_catid(token: str) -> bool:
    """Determina si un token inicial corresponde a un CatID del estándar UCS."""
    if not token or len(token) < 3 or len(token) > 22:
        return False
    if "-" in token and token != "UIGlitch-Futuristic":
        return False
    upper = token.upper()
    return upper.startswith(VALID_UCS_PREFIXES)


def _clean_human_text(raw: str) -> str:
    """Limpia puntos, guiones bajos y códigos numéricos iniciales de un nombre de archivo."""
    text = re.sub(r"^\d{4,8}\s*[-_]\s*", "", raw)
    text = text.replace(".", " ").replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip(" -_,")
    return text


def parse_ucs_filename(stem: str, parent_folder: str = "", full_path: Path | None = None) -> dict[str, str]:
    """
    Extrae CatID, Description, Vendor y Library tanto de archivos con convención UCS
    como de colecciones organizadas por carpetas temáticas (ej. 10000+ Audio Assests).
    """
    parts = [p.strip() for p in stem.split("_") if p.strip()]

    # Caso 1: Formato UCS genuino (ej. DSGNRise_Bell Calling..._Ocular Sounds_Epic Risers)
    if len(parts) >= 3 and is_valid_ucs_catid(parts[0]):
        if len(parts) >= 5:
            catid = parts[0]
            description = parts[1]
            vendor = parts[2]
            sub_lib = parts[3]
            collection = " - ".join(parts[4:])
            library = f"{sub_lib} ({collection})" if collection and collection != sub_lib else sub_lib
        elif len(parts) == 4:
            catid, description, vendor, library = parts[0], parts[1], parts[2], parts[3]
        else:
            catid, description, vendor = parts[0], parts[1], parts[2]
            library = parent_folder
        return {
            "catid": catid,
            "description": description,
            "vendor": vendor,
            "library": library,
        }

    # Caso 2: Archivos con prefijo UCS separado por guion (ej. SCIEnrg-Massive_dark_purple_-Elevenlabs)
    hyphen_parts = [p.strip(" _-") for p in stem.split("-") if p.strip(" _-")]
    if len(hyphen_parts) >= 2 and is_valid_ucs_catid(hyphen_parts[0]):
        catid = hyphen_parts[0]
        if len(hyphen_parts) >= 3:
            description = _clean_human_text(" ".join(hyphen_parts[1:-1]))
            vendor = _clean_human_text(hyphen_parts[-1])
        else:
            description = _clean_human_text(hyphen_parts[1])
            vendor = ""
        return {
            "catid": catid,
            "description": description,
            "vendor": vendor,
            "library": parent_folder,
        }

    # Caso 3: Archivos sin estructura UCS (organizados por carpetas temáticas)
    clean_stem = _clean_human_text(stem)
    clean_parent = _clean_human_text(parent_folder)
    vendor = ""
    library = parent_folder

    if full_path is not None:
        path_parts = full_path.parts
        for part in path_parts:
            if part in KNOWN_BUNDLE_VENDORS:
                vendor = part
                break
        if "2000+ Sound Effects" in path_parts:
            if parent_folder != "2000+ Sound Effects":
                library = f"2000+ Sound Effects - {parent_folder}"
            else:
                library = "2000+ Sound Effects"
        elif "We Sound Effects Bundle 2020" in path_parts:
            library = f"We Sound Effects Bundle 2020 - {parent_folder}"

    if clean_parent and clean_parent.lower() not in clean_stem.lower() and clean_parent != "2000+ Sound Effects":
        description = f"{clean_parent} - {clean_stem}"
    else:
        description = clean_stem

    return {
        "catid": "",
        "description": description,
        "vendor": vendor,
        "library": library,
    }


def extract_file_metadata(file_path: Path) -> SFXRecord:
    """Extrae metadatos completos de un archivo de audio hacia un SFXRecord."""
    resolved = file_path.resolve()
    stat = resolved.stat()
    duration = parse_audio_duration(resolved)
    parsed = parse_ucs_filename(resolved.stem, parent_folder=resolved.parent.name, full_path=resolved)

    return SFXRecord(
        filename=resolved.name,
        path=str(resolved),
        size_bytes=stat.st_size,
        duration_secs=duration,
        catid=parsed["catid"],
        description=parsed["description"],
        vendor=parsed["vendor"],
        library=parsed["library"],
    )


def iter_audio_files(root_dir: Path, existing_paths: set[str] | None = None) -> Iterator[Path]:
    """Itera sobre los archivos de audio válidos ignorando basura de macOS/temporales y ya procesados."""
    skip_set = existing_paths or set()
    incoming_root = root_dir.resolve() / ".incoming"
    for path in root_dir.rglob("*"):
        if not path.is_file():
            continue
        if any(
            part == "__MACOSX" or part.startswith(".BetterZipTempFolder")
            for part in path.parts
        ):
            continue
        if path.name.startswith("._") or path.name == ".DS_Store":
            continue
        if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue
        resolved_path = path.resolve()
        if incoming_root in resolved_path.parents:
            continue
        resolved_str = str(resolved_path)
        if resolved_str in skip_set:
            continue
        yield path
