"""Script CLI para ejecutar análisis acústico por lotes sobre los archivos catalogados en SQLite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio.analyzer import analyze_wav_file
from src.config import DEFAULT_DB_PATH, setup_logging
from src.database.db import SFXDatabase

logger = setup_logging("sfx_catalog.scripts.analyze_audio")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extrae métricas acústicas (RMS, centroide, rolloff, transitorios) para el catálogo SFX."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Ruta de la base SQLite (por defecto: data/sfx.db).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Tamaño de lote para actualizar SQLite (por defecto: 100).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Límite máximo de archivos a analizar en esta sesión.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-analizar incluso archivos que ya tienen rms_energy calculado.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db = SFXDatabase(db_path=args.db_path)
    db.initialize_schema()

    rows = db.fetch_all()
    if not args.force:
        rows = [r for r in rows if r.get("rms_energy") is None]

    if args.limit is not None:
        rows = rows[: args.limit]

    logger.info("Archivos pendientes de análisis acústico: %d", len(rows))
    updates: list[tuple[float, float, float, float, str, int]] = []
    processed = 0

    for row in rows:
        file_path = Path(row["path"])
        if not file_path.exists() or file_path.suffix.lower() != ".wav":
            continue
        features = analyze_wav_file(file_path)
        updates.append(
            (
                features.rms_energy,
                features.spectral_centroid,
                features.spectral_rolloff,
                features.transients_per_sec,
                features.tags_as_string(),
                int(row["id"]),
            )
        )
        processed += 1
        if len(updates) >= args.batch_size:
            db.update_acoustic_features_batch(updates)
            updates.clear()
            logger.info("Progreso análisis acústico: %d / %d", processed, len(rows))

    if updates:
        db.update_acoustic_features_batch(updates)
        updates.clear()

    logger.info("Análisis acústico finalizado. Total procesados: %d", processed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

