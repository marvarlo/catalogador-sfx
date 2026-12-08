"""Script CLI para escanear la biblioteca de sonidos, poblar SQLite + FTS5 y exportar catalog.json."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio.analyzer import analyze_wav_file
from src.audio.metadata import extract_file_metadata, iter_audio_files
from src.classifiers.sfx_classifier import classify_by_rules
from src.config import DEFAULT_DB_PATH, DEFAULT_JSON_PATH, DEFAULT_LIBRARY_PATH, setup_logging
from src.database.db import SFXDatabase, SFXRecord
from src.exporters.json_exporter import export_db_to_json

logger = setup_logging("sfx_catalog.scripts.scan_library")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Escanea una biblioteca local de SFX, extrae metadatos y actualiza SQLite + FTS5."
    )
    parser.add_argument(
        "--library-path",
        type=Path,
        default=DEFAULT_LIBRARY_PATH,
        help="Ruta raíz de la biblioteca de sonidos (por defecto: E:\\IA\\THE_ULTIMATE_SOUND_FX_BUNDLE).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Ruta de la base de datos SQLite (por defecto: data/sfx.db).",
    )
    parser.add_argument(
        "--json-path",
        type=Path,
        default=DEFAULT_JSON_PATH,
        help="Ruta del archivo catalog.json exportado (por defecto: data/catalog.json).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Tamaño de lote para inserciones en SQLite (por defecto: 500).",
    )
    parser.add_argument(
        "--apply-rules",
        action="store_true",
        default=True,
        help="Pre-clasificar sonidos mediante reglas de función sonora + UCS durante el escaneo.",
    )
    parser.add_argument(
        "--no-rules",
        action="store_false",
        dest="apply_rules",
        help="Dejar category y subcategory vacíos durante el escaneo.",
    )
    parser.add_argument(
        "--analyze-audio",
        action="store_true",
        help="Ejecutar análisis acústico (RMS, centroide, rolloff, transitorios) durante el escaneo.",
    )
    parser.add_argument(
        "--export-json",
        action="store_true",
        default=True,
        help="Exportar catálogo completo a data/catalog.json al finalizar.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocesar archivos aunque ya existan en la base de datos.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Límite opcional de archivos a escanear.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.library_path.exists():
        logger.error("La ruta de la biblioteca no existe: %s", args.library_path)
        return 1

    db = SFXDatabase(db_path=args.db_path)
    db.initialize_schema()

    existing_paths = set() if args.force else db.get_existing_paths()
    logger.info(
        "Iniciando escaneo en %s (archivos ya en base: %d, force=%s)",
        args.library_path,
        len(existing_paths),
        args.force,
    )

    batch: list[SFXRecord] = []
    scanned = 0
    inserted_total = 0

    for audio_path in iter_audio_files(args.library_path, existing_paths=existing_paths):
        try:
            rec = extract_file_metadata(audio_path)
            if not math.isfinite(rec.duration_secs) or rec.duration_secs <= 0:
                logger.warning(
                    "Se omite %s: no se pudo determinar una duración válida.",
                    audio_path,
                )
                continue

            if args.analyze_audio and audio_path.suffix.lower() == ".wav":
                features = analyze_wav_file(audio_path)
                rec.rms_energy = features.rms_energy
                rec.spectral_centroid = features.spectral_centroid
                rec.spectral_rolloff = features.spectral_rolloff
                rec.transients_per_sec = features.transients_per_sec
                rec.audio_tags = features.tags_as_string()

            if args.apply_rules:
                cat, subcat = classify_by_rules(
                    filename=rec.filename,
                    description=rec.description,
                    catid=rec.catid,
                    library=rec.library,
                    audio_tags=rec.audio_tags,
                )
                rec.category = cat
                rec.subcategory = subcat
                rec.classified_by = "rules"

            batch.append(rec)
            scanned += 1

            if len(batch) >= args.batch_size:
                inserted_total += db.upsert_records(batch, skip_existing=not args.force)
                batch.clear()

            if args.limit is not None and scanned >= args.limit:
                break
        except Exception as exc:
            logger.error("Error procesando %s: %s", audio_path, exc)

    if batch:
        inserted_total += db.upsert_records(batch, skip_existing=not args.force)
        batch.clear()

    stats = db.get_stats()
    logger.info(
        "Escaneo finalizado. Nuevos/actualizados: %d | Total en DB: %d | Clasificados: %d",
        inserted_total,
        stats["total_files"],
        stats["classified_files"],
    )

    if args.export_json:
        export_db_to_json(db, json_path=args.json_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

