"""Script CLI para extraer embeddings semánticos de audio (512-d) y etiquetas Zero-Shot con CLAP + ROCm."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio.analyzer import analyze_wav_file
from src.audio.clap_engine import DEFAULT_CLAP_MODEL, CLAPEngine, embedding_to_bytes
from src.classifiers.sfx_classifier import classify_by_rules
from src.config import DEFAULT_DB_PATH, DEFAULT_JSON_PATH, SUPPORTED_AUDIO_EXTENSIONS, setup_logging
from src.database.db import SFXDatabase
from src.exporters.json_exporter import export_db_to_json

logger = setup_logging("sfx_catalog.scripts.index_clap")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera embeddings CLAP (512-d), etiquetas Zero-Shot acústicas y métricas DSP en SQLite."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Ruta de la base SQLite (por defecto: data/sfx.db).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_CLAP_MODEL,
        help=f"Modelo HuggingFace CLAP (por defecto: {DEFAULT_CLAP_MODEL}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Dispositivo PyTorch ('cuda' para Radeon 890M vía ROCm o 'cpu'). Auto-detectado por defecto.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Tamaño de lote de audios para inferencia CLAP en GPU (por defecto: 16).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Límite opcional de archivos a procesar en esta sesión (permite reanudación).",
    )
    parser.add_argument(
        "--no-acoustics",
        action="store_false",
        dest="include_acoustics",
        default=True,
        help="Omitir el cálculo simultáneo de RMS, centroide, rolloff y transitorios.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-indexar incluso archivos que ya tengan embeddings CLAP.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db = SFXDatabase(db_path=args.db_path)
    db.initialize_schema()

    if args.force:
        pending = db.fetch_all()[: args.limit] if args.limit else db.fetch_all()
    else:
        pending = db.fetch_unembedded_sfx(model_name=args.model, limit=args.limit)
    if not pending:
        logger.info("Todos los archivos ya cuentan con embeddings CLAP (%s).", args.model)
        return 0

    logger.info("Archivos pendientes de indexación CLAP: %d", len(pending))
    engine = CLAPEngine(model_name=args.model, device=args.device)

    total_processed = 0
    for idx in range(0, len(pending), args.batch_size):
        chunk = pending[idx : idx + args.batch_size]
        valid_rows = []
        valid_paths: list[Path] = []

        for row in chunk:
            p = Path(row["path"])
            if p.exists() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                valid_rows.append(row)
                valid_paths.append(p)

        if not valid_paths:
            continue

        clap_outputs = engine.encode_audios_and_tag(valid_paths, top_k_tags=3)

        emb_batch: list[tuple[int, str, int, bytes]] = []
        acoustic_batch: list[tuple[float, float, float, float, str, int]] = []
        class_batch: list[tuple[str, str, str, str, int]] = []

        for row, wav_path, (vec, clap_tags) in zip(valid_rows, valid_paths, clap_outputs):
            sfx_id = int(row["id"])
            emb_blob = embedding_to_bytes(vec)
            emb_batch.append((sfx_id, args.model, int(vec.shape[0]), emb_blob))

            if args.include_acoustics:
                dsp = analyze_wav_file(wav_path)
                merged_tags = ", ".join(clap_tags + dsp.audio_tags)
                acoustic_batch.append(
                    (
                        dsp.rms_energy,
                        dsp.spectral_centroid,
                        dsp.spectral_rolloff,
                        dsp.transients_per_sec,
                        merged_tags,
                        sfx_id,
                    )
                )
            else:
                merged_tags = ", ".join(clap_tags)

            # Si el registro fue clasificado solo por reglas iniciales, enriquecer con las etiquetas CLAP
            if (row.get("classified_by") or "rules") == "rules":
                cat, subcat = classify_by_rules(
                    filename=row.get("filename", ""),
                    description=row.get("description", ""),
                    catid=row.get("catid", ""),
                    library=row.get("library", ""),
                    audio_tags=merged_tags,
                )
                class_batch.append((cat, subcat, merged_tags, "rules+clap", sfx_id))

        if acoustic_batch:
            db.update_acoustic_features_batch(acoustic_batch)
        if class_batch:
            db.update_classifications_batch(class_batch)
        db.upsert_embeddings_batch(emb_batch)

        total_processed += len(valid_rows)
        if total_processed % (args.batch_size * 10) == 0 or total_processed == len(pending):
            logger.info("Progreso CLAP + Acústica: %d / %d completados", total_processed, len(pending))

    export_db_to_json(db, json_path=DEFAULT_JSON_PATH)
    logger.info("Indexación CLAP finalizada exitosamente (%d sonidos procesados).", total_processed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

