"""Local processing and cataloging for newly uploaded sound effects."""

from __future__ import annotations

import math
import re
import shutil
import unicodedata
import urllib.error
from pathlib import Path
from typing import Any

from src.audio.analyzer import analyze_wav_file
from src.audio.metadata import extract_file_metadata, is_valid_ucs_catid, parse_ucs_filename
from src.classifiers.sfx_classifier import classify_by_rules
from src.config import DEFAULT_UPLOAD_ROOT, SUPPORTED_AUDIO_EXTENSIONS, setup_logging
from src.database.db import SFXDatabase
from src.llm.gemma_client import GemmaClient

logger = setup_logging("sfx_catalog.api.upload")

_TAG_TO_CATID = {
    "cinematic-riser-buildup": "DSGNRise",
    "deep-sub-impact-hit": "DSGNImpt",
    "epic-braaam-horn": "DSGNBram",
    "fast-whoosh-whip": "DSGNWhsh",
    "dark-eerie-drone": "DSGNDron",
    "airy-ethereal-drone": "DSGNDron",
    "rhythmic-pulsing-drone": "DSGNRythm",
    "granular-processed-synth": "DSGNGran",
    "spaceship-thruster-scifi": "SCIShip",
    "scifi-laser-weapon": "SCIWeap",
    "ui-digital-glitch": "UIGlitch-Futuristic",
    "robot-servo-mechanics": "ROBTMvmt",
    "vehicle-car-engine": "VEHMisc",
    "footsteps-walking-foley": "FOLYFeet",
    "cloth-gear-rustle": "FOLYClth",
    "camera-shutter-flash": "COMCam",
    "magic-spell-elemental": "MAGSpel",
    "sword-blade-combat": "WEAPSwrd",
    "gore-flesh-stab": "GOREStab",
    "monster-creature-roar": "CREAMnstr",
    "human-horror-vocal": "CREAHmn",
    "heavy-explosion-blast": "EXPLDsgn",
    "fire-flame-crackle": "FIRE",
    "water-splash-liquid": "WATR",
    "stone-rock-shatter": "ROCK",
    "wind-gust-howling": "WIND",
    "urban-city-ambience": "AMB",
    "nature-forest-ambience": "AMB",
    "kitchen-cooking-foley": "FOOD",
    "gym-weights-workout": "SPRT",
    "door-creak-slam": "DOOR",
    "musical-strings-choir": "MUSC",
    "metallic-resonant-texture": "METL",
    "distorted-industrial-noise": "MACH",
}


class UploadValidationError(ValueError):
    """Raised when an upload is not a supported, readable audio file."""


def _safe_component(value: str, fallback: str, max_length: int = 72) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", text)
    text = re.sub(r"\s+", " ", text.replace("_", " ")).strip(" .-_")
    text = text[:max_length].rstrip(" .")
    if not text:
        text = fallback
    if text.split(".", 1)[0].upper() in {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }:
        text = f"_{text}"
    return text


def _safe_label(value: str, fallback: str) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:120].rstrip() or fallback


def _gemma_ucs_parts(value: Any) -> tuple[str, str, str, str] | None:
    if not isinstance(value, str) or not value.strip() or "/" in value or "\\" in value:
        return None

    stem = Path(value.strip()).stem
    parts = [part.strip() for part in stem.split("_") if part.strip()]
    if len(parts) < 3 or not is_valid_ucs_catid(parts[0]):
        return None

    return (
        parts[0],
        _safe_component(parts[1], "Sound Effect", 80),
        _safe_component(parts[2], "SFX Catalog", 32),
        _safe_component(" ".join(parts[3:]), "Uploads", 40) if len(parts) > 3 else "Uploads",
    )


def _build_ucs_filename(
    catid: str,
    description: str,
    vendor: str,
    library: str,
    extension: str,
    duplicate_number: int = 1,
) -> str:
    if duplicate_number > 1:
        description = f"{description} ({duplicate_number:02d})"
    parts = (
        _safe_component(catid, "DSGN", 22),
        _safe_component(description, "Sound Effect", 80),
        _safe_component(vendor, "SFX Catalog", 32),
        _safe_component(library, "Uploads", 40),
    )
    return f"{'_'.join(parts)}{extension.lower()}"


def _result_text(result: dict[str, Any], key: str) -> str:
    value = result.get(key)
    return value.strip() if isinstance(value, str) else ""


def _first_description(result: dict[str, Any]) -> str:
    descriptions = result.get("Descriptions_EN")
    if isinstance(descriptions, list):
        for description in descriptions:
            if isinstance(description, str) and description.strip():
                return description.strip()
    if isinstance(descriptions, str):
        return descriptions.strip()
    return ""


def process_uploaded_audio(
    upload_path: Path,
    original_filename: str,
    db: SFXDatabase,
    clap_engine: Any,
    destination_root: Path | str = DEFAULT_UPLOAD_ROOT,
    gemma_client: GemmaClient | None = None,
) -> dict[str, Any]:
    """Analyze an uploaded sound, then atomically catalog it and its CLAP embedding."""
    extension = Path(original_filename).suffix.lower()
    if extension not in SUPPORTED_AUDIO_EXTENSIONS:
        raise UploadValidationError("Formato no compatible. Usa WAV, MP3, FLAC, AIFF o AIF.")
    if not upload_path.is_file() or upload_path.stat().st_size == 0:
        raise UploadValidationError("El archivo está vacío o no se pudo recibir.")

    metadata = extract_file_metadata(upload_path)
    parsed_name = parse_ucs_filename(Path(original_filename).stem, parent_folder="Uploads")
    metadata.filename = original_filename
    metadata.catid = parsed_name["catid"]
    metadata.description = parsed_name["description"]
    metadata.vendor = parsed_name["vendor"] or "SFX Catalog"
    metadata.library = parsed_name["library"] or "Uploads"

    acoustic = analyze_wav_file(upload_path)
    if not math.isfinite(acoustic.duration_secs) or acoustic.duration_secs <= 0:
        raise UploadValidationError(
            "No se pudo leer la duración del audio. Comprueba que el archivo no esté dañado."
        )

    embedding, clap_tags = clap_engine.encode_single_audio_detailed(upload_path, top_k_tags=5)
    if not clap_tags or len(embedding) == 0:
        raise UploadValidationError("CLAP no pudo analizar el contenido del archivo.")

    clap_tag_text = ", ".join(tag["tag"] for tag in clap_tags)
    combined_tags = ", ".join([clap_tag_text, *acoustic.audio_tags]).strip(", ")
    top_tag = str(clap_tags[0]["tag"])
    fallback_catid = _TAG_TO_CATID.get(top_tag, "DSGN")
    catid = metadata.catid if is_valid_ucs_catid(metadata.catid) else fallback_catid

    category, subcategory = classify_by_rules(
        filename=original_filename,
        description=metadata.description,
        catid=catid,
        library=metadata.library,
        audio_tags=combined_tags,
    )

    acoustic_summary = (
        f"duration={acoustic.duration_secs:.2f}s, RMS={acoustic.rms_energy:.4f}, "
        f"spectral_centroid={acoustic.spectral_centroid:.1f}Hz, "
        f"spectral_rolloff={acoustic.spectral_rolloff:.1f}Hz, "
        f"transients_per_sec={acoustic.transients_per_sec:.2f}, "
        f"acoustic_tags={', '.join(acoustic.audio_tags)}"
    )
    gemma_result: dict[str, Any] = {}
    client = gemma_client or GemmaClient()
    if client.is_available():
        try:
            gemma_result = client.describe_audio_from_analysis(
                filename=original_filename,
                acoustic_summary=acoustic_summary,
                clap_tags=clap_tags,
                similar_sfx=[],
            )
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            logger.warning("Gemma no pudo sugerir metadatos para %s; se usará CLAP/reglas: %s", original_filename, exc)

    suggested_parts = _gemma_ucs_parts(gemma_result.get("Suggested_UCS_Filename"))
    gemma_category = _result_text(gemma_result, "Category")
    gemma_subcategory = _result_text(gemma_result, "SubCategory")
    gemma_description = _first_description(gemma_result)
    if suggested_parts:
        catid, name_description, vendor, library = suggested_parts
        category = gemma_category or category
        subcategory = gemma_subcategory or subcategory
        metadata.description = gemma_description or name_description
    elif not is_valid_ucs_catid(metadata.catid):
        name_description = metadata.description
        vendor = metadata.vendor
        library = metadata.library
        tag_description = top_tag.replace("-", " ")
        if tag_description.casefold() not in name_description.casefold():
            name_description = f"{name_description} {tag_description}".strip()
        name_description = gemma_description or name_description
        metadata.description = gemma_description or metadata.description
    else:
        name_description = gemma_description or metadata.description
        vendor = metadata.vendor
        library = metadata.library
    category = gemma_category or category
    subcategory = gemma_subcategory or subcategory

    category = _safe_label(category, "SFX - Designed Sound Effects")
    subcategory = _safe_label(subcategory, "Miscellaneous Sound Effects")
    category_directory = _safe_component(category, "SFX - Designed Sound Effects")
    subcategory_directory = _safe_component(subcategory, "Miscellaneous Sound Effects")
    destination_root = Path(destination_root).resolve()
    target_directory = destination_root / category_directory / subcategory_directory
    target_directory.mkdir(parents=True, exist_ok=True)

    db.initialize_schema()
    duplicate_number = 1
    while True:
        filename = _build_ucs_filename(
            catid=catid,
            description=name_description,
            vendor=vendor,
            library=library,
            extension=extension,
            duplicate_number=duplicate_number,
        )
        destination = target_directory / filename
        if not destination.exists() and db.get_by_path(str(destination)) is None:
            break
        duplicate_number += 1

    metadata.filename = filename
    metadata.path = str(destination)
    metadata.size_bytes = upload_path.stat().st_size
    metadata.duration_secs = acoustic.duration_secs
    metadata.catid = catid
    metadata.category = category
    metadata.subcategory = subcategory
    metadata.vendor = vendor
    metadata.library = library
    metadata.audio_tags = combined_tags
    metadata.rms_energy = acoustic.rms_energy
    metadata.spectral_centroid = acoustic.spectral_centroid
    metadata.spectral_rolloff = acoustic.spectral_rolloff
    metadata.transients_per_sec = acoustic.transients_per_sec
    gemma_used = bool(suggested_parts or gemma_category or gemma_subcategory or gemma_description)
    metadata.classified_by = "gemma+clap" if gemma_used else "rules+clap"

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(upload_path), str(destination))
    try:
        from src.audio.clap_engine import embedding_to_bytes

        sfx_id = db.insert_record_with_embedding(
            record=metadata,
            model_name=clap_engine.model_name,
            dimensions=int(embedding.shape[-1]),
            embedding=embedding_to_bytes(embedding),
        )
    except Exception:
        destination.unlink(missing_ok=True)
        raise

    logger.info(
        "Sonido cargado: id=%d, categoría=%s > %s, archivo=%s",
        sfx_id,
        category,
        subcategory,
        destination,
    )
    return {
        "id": sfx_id,
        "filename": filename,
        "path": str(destination),
        "category": category,
        "subcategory": subcategory,
        "duration_secs": acoustic.duration_secs,
        "audio_tags": combined_tags,
        "gemma_used": gemma_used,
    }
