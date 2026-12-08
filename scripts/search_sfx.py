"""Script CLI para buscar efectos de sonido mediante FTS5, búsqueda semántica CLAP o modo Híbrido."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_DB_PATH, setup_logging
from src.database.db import SFXDatabase

logger = setup_logging("sfx_catalog.scripts.search_sfx")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Busca efectos de sonido en el catálogo vía FTS5, CLAP Semántico o Híbrido."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="",
        help="Consulta de búsqueda (ej. 'futuristic mechanical spaceship riser').",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Ruta de la base SQLite (por defecto: data/sfx.db).",
    )
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Usar búsqueda vectorial Text-to-Audio mediante embeddings CLAP.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Combinar búsqueda léxica FTS5 + similitud acústica CLAP (Reciprocal Rank Fusion).",
    )
    parser.add_argument(
        "--similar-to",
        type=Path,
        default=None,
        help="Ruta a un archivo de audio (WAV/MP3) para buscar a qué sonidos del catálogo se parece.",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Filtrar por categoría exacta (ej. 'SFX - Vehicle / Automotive').",
    )
    parser.add_argument(
        "--subcategory",
        type=str,
        default=None,
        help="Filtrar por subcategoría exacta.",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Duración máxima en segundos (ej. 3.0).",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=None,
        help="Duración mínima en segundos.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Cantidad máxima de resultados a devolver (por defecto: 20).",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Mostrar resumen estadístico del catálogo, categorías y embeddings.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Imprimir resultados en formato JSON.",
    )
    return parser.parse_args(argv)


def _to_fts_or_query(raw_query: str) -> str:
    """Convierte una frase natural en una consulta FTS5 flexible si no contiene operadores FTS."""
    if any(op in raw_query for op in ("AND", "OR", "NOT", '"', "*")):
        return raw_query
    tokens = [t.strip() for t in raw_query.replace(",", " ").split() if len(t.strip()) >= 2]
    return " OR ".join(tokens) if tokens else raw_query


def _hybrid_search(
    db: SFXDatabase,
    query: str,
    category: str | None,
    max_duration: float | None,
    min_duration: float | None,
    limit: int,
) -> list[dict[str, Any]]:
    """Combina resultados FTS5 y CLAP Text-to-Audio mediante Reciprocal Rank Fusion (RRF)."""
    from src.audio.clap_engine import CLAPEngine, search_by_clap_similarity

    fts_query = _to_fts_or_query(query)
    try:
        fts_hits = db.search_fts(
            match_query=fts_query,
            category=category,
            max_duration=max_duration,
            min_duration=min_duration,
            limit=limit * 3,
        )
    except Exception:
        fts_hits = []

    engine = CLAPEngine()
    clap_hits = search_by_clap_similarity(
        db=db,
        engine=engine,
        query_text=query,
        category=category,
        max_duration=max_duration,
        min_duration=min_duration,
        limit=limit * 3,
    )

    scores: dict[int, float] = {}
    items_by_id: dict[int, dict[str, Any]] = {}
    k = 60.0

    for rank_idx, item in enumerate(fts_hits):
        sid = int(item["id"])
        scores[sid] = scores.get(sid, 0.0) + (1.0 / (k + rank_idx + 1))
        items_by_id[sid] = item

    for rank_idx, item in enumerate(clap_hits):
        sid = int(item["id"])
        scores[sid] = scores.get(sid, 0.0) + (1.2 / (k + rank_idx + 1))
        if sid in items_by_id:
            items_by_id[sid]["similarity"] = item.get("similarity")
        else:
            items_by_id[sid] = item

    ranked_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:limit]
    results = []
    for sid in ranked_ids:
        entry = items_by_id[sid]
        entry["hybrid_score"] = round(scores[sid], 5)
        results.append(entry)
    return results


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db = SFXDatabase(db_path=args.db_path)

    if args.stats:
        stats = db.get_stats()
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    if args.similar_to is not None:
        if not args.similar_to.exists():
            logger.error("No existe el archivo de audio de referencia: %s", args.similar_to)
            return 1
        from src.audio.clap_engine import CLAPEngine, search_by_audio_file_similarity

        engine = CLAPEngine()
        _, zero_shot_tags, results = search_by_audio_file_similarity(
            db=db,
            engine=engine,
            audio_path=args.similar_to,
            category=args.category,
            max_duration=args.max_duration,
            min_duration=args.min_duration,
            limit=args.limit,
        )
        if not args.json:
            tags_preview = ", ".join(f"{t['tag']} ({t['score']:.2f})" for t in zero_shot_tags[:4])
            logger.info("Perfil acústico CLAP detectado: %s", tags_preview)
    elif args.query and args.hybrid:
        results = _hybrid_search(
            db=db,
            query=args.query,
            category=args.category,
            max_duration=args.max_duration,
            min_duration=args.min_duration,
            limit=args.limit,
        )
    elif args.query and args.semantic:
        from src.audio.clap_engine import CLAPEngine, search_by_clap_similarity

        engine = CLAPEngine()
        results = search_by_clap_similarity(
            db=db,
            engine=engine,
            query_text=args.query,
            category=args.category,
            max_duration=args.max_duration,
            min_duration=args.min_duration,
            limit=args.limit,
        )
    elif args.query:
        results = db.search_fts(
            match_query=args.query,
            category=args.category,
            max_duration=args.max_duration,
            min_duration=args.min_duration,
            limit=args.limit,
        )
    elif args.category:
        results = db.search_by_category(
            category=args.category,
            subcategory=args.subcategory,
            max_duration=args.max_duration,
            limit=args.limit,
        )
    else:
        logger.error("Debes proporcionar una consulta de búsqueda, --category o --stats.")
        return 1

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        logger.info("Se encontraron %d resultados:", len(results))
        for item in results:
            sim_str = f" | sim={item['similarity']:.3f}" if "similarity" in item and item["similarity"] is not None else ""
            tags_str = f" | tags=[{item.get('audio_tags', '')}]" if item.get("audio_tags") else ""
            print(
                f"[{item['id']:4d}] ({item['duration_secs']:6.2f}s){sim_str} "
                f"{item['category']} > {item['subcategory']} | "
                f"{item['description']}{tags_str}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
