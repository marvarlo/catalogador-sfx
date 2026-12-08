"""Script CLI para clasificar sonidos del catálogo mediante Gemma (Lemonade Server) o reglas."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifiers.sfx_classifier import classify_by_rules, classify_catalog_with_gemma
from src.config import DEFAULT_DB_PATH, DEFAULT_JSON_PATH, DEFAULT_LLM_MODEL, LLM_BASE_URL, setup_logging
from src.database.db import SFXDatabase
from src.exporters.json_exporter import export_db_to_json
from src.llm.gemma_client import GemmaClient

logger = setup_logging("sfx_catalog.scripts.classify_sfx")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clasifica efectos de sonido en SQLite usando Gemma local o motor de reglas."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Ruta de la base SQLite (por defecto: data/sfx.db).",
    )
    parser.add_argument(
        "--mode",
        choices=("gemma", "rules"),
        default="gemma",
        help="Modo de clasificación: 'gemma' (LLM local en localhost:13305) o 'rules'.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_LLM_MODEL,
        help="Modelo en Lemonade Server (ej. gemma4-it-e4b-FLM o gemma4-it-12b-FLM).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=LLM_BASE_URL,
        help="URL base del servidor LLM (por defecto: http://localhost:13305/v1).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Cantidad de sonidos por petición a Gemma (por defecto: 10).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Cantidad máxima de registros a clasificar en esta ejecución (0 = sin límite).",
    )
    parser.add_argument(
        "--refine-rules",
        action="store_true",
        help="Re-clasificar con Gemma aquellos registros que fueron clasificados inicialmente por 'rules'.",
    )
    parser.add_argument(
        "--export-json",
        action="store_true",
        help="Exportar data/catalog.json tras finalizar la clasificación.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db = SFXDatabase(db_path=args.db_path)
    db.initialize_schema()

    limit = None if args.limit == 0 else args.limit

    if args.mode == "rules":
        pending = db.fetch_unclassified(limit=limit)
        updates: list[tuple[str, str, str, str, int]] = []
        for row in pending:
            cat, subcat = classify_by_rules(
                filename=row.get("filename", ""),
                description=row.get("description", ""),
                catid=row.get("catid", ""),
                library=row.get("library", ""),
                audio_tags=row.get("audio_tags", ""),
            )
            updates.append((cat, subcat, row.get("audio_tags") or "", "rules", int(row["id"])))
        updated = db.update_classifications_batch(updates)
        logger.info("Clasificados %d registros mediante motor de reglas.", updated)
    else:
        client = GemmaClient(base_url=args.base_url, model=args.model)
        if not client.is_available():
            logger.error("El servidor LLM en %s no está disponible.", args.base_url)
            return 1
        updated = classify_catalog_with_gemma(
            db=db,
            client=client,
            limit=limit,
            batch_size=args.batch_size,
            refine_rules=args.refine_rules,
        )
        logger.info("Clasificados/refinados %d registros con %s.", updated, args.model)

    if args.export_json:
        export_db_to_json(db, json_path=DEFAULT_JSON_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

