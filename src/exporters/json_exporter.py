"""Exportación e importación entre SQLite (fuente principal) y data/catalog.json."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import DEFAULT_JSON_PATH, setup_logging
from src.database.db import SFXDatabase, SFXRecord

logger = setup_logging("sfx_catalog.exporters.json")


def export_db_to_json(db: SFXDatabase, json_path: Path | str = DEFAULT_JSON_PATH) -> int:
    """Exporta todos los registros de SQLite hacia un archivo JSON estructurado."""
    target = Path(json_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = db.fetch_all()

    payload = {
        "total": len(rows),
        "items": rows,
    }
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Catálogo exportado a JSON (%d registros) en %s", len(rows), target)
    return len(rows)


def import_json_to_db(
    db: SFXDatabase,
    json_path: Path | str = DEFAULT_JSON_PATH,
    skip_existing: bool = True,
) -> int:
    """Importa registros desde un archivo catalog.json hacia SQLite."""
    source = Path(json_path)
    if not source.exists():
        raise FileNotFoundError(f"No existe el archivo JSON: {source}")

    raw = json.loads(source.read_text(encoding="utf-8"))
    items = raw.get("items", raw) if isinstance(raw, dict) else raw

    records: list[SFXRecord] = []
    for item in items:
        records.append(
            SFXRecord(
                filename=item["filename"],
                path=item["path"],
                size_bytes=int(item.get("size_bytes", 0)),
                duration_secs=float(item.get("duration_secs", 0.0)),
                catid=item.get("catid", ""),
                category=item.get("category", ""),
                subcategory=item.get("subcategory", ""),
                description=item.get("description", ""),
                vendor=item.get("vendor", ""),
                library=item.get("library", ""),
                audio_tags=item.get("audio_tags", ""),
                rms_energy=item.get("rms_energy"),
                spectral_centroid=item.get("spectral_centroid"),
                spectral_rolloff=item.get("spectral_rolloff"),
                transients_per_sec=item.get("transients_per_sec"),
                classified_by=item.get("classified_by", ""),
            )
        )

    inserted = db.upsert_records(records, skip_existing=skip_existing)
    logger.info("Importados %d registros desde %s hacia SQLite", inserted, source)
    return inserted

