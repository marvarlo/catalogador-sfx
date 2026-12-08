"""Script CLI para analizar un archivo de audio externo, descubrir a qué se parece, generar descripciones y catalogarlo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio.analyzer import analyze_wav_file
from src.audio.clap_engine import CLAPEngine, embedding_to_bytes, search_by_audio_file_similarity
from src.audio.metadata import extract_file_metadata
from src.classifiers.sfx_classifier import classify_by_rules
from src.config import DEFAULT_DB_PATH, DEFAULT_LLM_MODEL, LLM_BASE_URL, setup_logging
from src.database.db import SFXDatabase
from src.llm.gemma_client import GemmaClient

logger = setup_logging("sfx_catalog.scripts.inspect_audio")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspecciona un archivo de audio, busca a qué sonidos del catálogo se parece y sugiere descripciones."
    )
    parser.add_argument(
        "audio_file",
        type=Path,
        help="Ruta del archivo de audio a analizar (ej. 'E:\\IA\\SFX\\SCIEnrg-Massive_dark_purple_-Elevenlabs.wav').",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Ruta de la base SQLite (por defecto: data/sfx.db).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="Cantidad de sonidos similares del catálogo a mostrar (por defecto: 5).",
    )
    parser.add_argument(
        "--gemma",
        action="store_true",
        help="Usar Gemma 4 local (localhost:13305) para redactar descripciones detalladas en ES/EN y nombre UCS.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_LLM_MODEL,
        help=f"Modelo en Lemonade Server cuando se usa --gemma (por defecto: {DEFAULT_LLM_MODEL}).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Guardar e indexar este archivo de audio directamente en la base de datos SQLite + FTS5 + Embeddings.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Devolver todo el informe en formato JSON estructurado.",
    )
    return parser.parse_args(argv)


def _synthesize_fast_descriptions(
    meta_desc: str,
    category: str,
    subcategory: str,
    clap_tags: list[dict[str, Any]],
    dsp_tags: list[str],
    neighbors: list[dict[str, Any]],
) -> list[str]:
    """Genera descripciones probables inmediatas combinando el análisis CLAP y los vecinos más cercanos."""
    top_prompts = [t["prompt"].replace("a ", "").replace("an ", "") for t in clap_tags[:2]]
    neighbor_descs = []
    for n in neighbors[:3]:
        d = n.get("description", "").strip()
        if d and d not in neighbor_descs:
            neighbor_descs.append(d)

    envelope_str = "con envolvente ascendente (riser/swell)" if "rising-envelope" in dsp_tags else (
        "con ataque pronunciado y caída (impact/hit)" if "decaying-impact-envelope" in dsp_tags else "de textura continua"
    )
    freq_str = "grave/sub-bajo" if "dark-low-sub" in dsp_tags else (
        "brillante de alta frecuencia" if "bright-high-freq" in dsp_tags else "de frecuencias medias balanceadas"
    )

    descriptions = [
        f"[{category} > {subcategory}] Efecto {freq_str} {envelope_str}, acústicamente similar a {top_prompts[0] if top_prompts else subcategory}.",
    ]
    if neighbor_descs:
        descriptions.append(
            f"Textura y diseño sonoro muy cercano a: '{neighbor_descs[0]}'"
            + (f" y '{neighbor_descs[1]}'." if len(neighbor_descs) > 1 else ".")
        )
    if meta_desc:
        descriptions.append(
            f"Descripción estandarizada para catálogo: {meta_desc}, {', '.join(t['tag'] for t in clap_tags[:3])}."
        )
    return descriptions


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    audio_path = args.audio_file.resolve()

    if not audio_path.exists():
        logger.error("No existe el archivo de audio: %s", audio_path)
        return 1

    db = SFXDatabase(db_path=args.db_path)
    db.initialize_schema()

    # 1. Metadatos y análisis DSP
    meta = extract_file_metadata(audio_path)
    dsp = analyze_wav_file(audio_path)

    # 2. Análisis CLAP y búsqueda Audio-a-Audio contra los 6,717 sonidos del catálogo
    engine = CLAPEngine()
    audio_vec, clap_tags, similar_sfx = search_by_audio_file_similarity(
        db=db,
        engine=engine,
        audio_path=audio_path,
        limit=args.top,
    )

    merged_tags_list = [t["tag"] for t in clap_tags[:3]] + dsp.audio_tags
    merged_tags_str = ", ".join(merged_tags_list)

    # 3. Clasificación por jerarquía de función sonora + contexto de vecinos
    cat, subcat = classify_by_rules(
        filename=meta.filename,
        description=meta.description,
        catid=meta.catid,
        library=meta.library,
        audio_tags=merged_tags_str,
    )
    # Si el nombre no dio pista clara y los vecinos más cercanos tienen alta similitud, heredar su categoría
    if cat == "SFX - General & Designed" and similar_sfx and similar_sfx[0]["similarity"] >= 0.55:
        cat = similar_sfx[0]["category"]
        subcat = similar_sfx[0]["subcategory"]

    fast_descriptions = _synthesize_fast_descriptions(
        meta_desc=meta.description,
        category=cat,
        subcategory=subcat,
        clap_tags=clap_tags,
        dsp_tags=dsp.audio_tags,
        neighbors=similar_sfx,
    )

    gemma_analysis: dict[str, Any] = {}
    if args.gemma:
        client = GemmaClient(base_url=LLM_BASE_URL, model=args.model)
        if client.is_available():
            acoustic_summary = (
                f"duration={dsp.duration_secs}s, rms={dsp.rms_energy}, "
                f"centroid={dsp.spectral_centroid}Hz, rolloff={dsp.spectral_rolloff}Hz, "
                f"transients/s={dsp.transients_per_sec}, dsp_tags={dsp.tags_as_string()}"
            )
            gemma_analysis = client.describe_audio_from_analysis(
                filename=meta.filename,
                acoustic_summary=acoustic_summary,
                clap_tags=clap_tags,
                similar_sfx=similar_sfx,
            )
            if gemma_analysis.get("Category") and gemma_analysis.get("SubCategory"):
                cat = str(gemma_analysis["Category"]).strip()
                subcat = str(gemma_analysis["SubCategory"]).strip()

    # 4. Guardar opcionalmente en SQLite + FTS5 + sfx_embeddings
    saved_id: int | None = None
    if args.save:
        meta.category = cat
        meta.subcategory = subcat
        meta.audio_tags = merged_tags_str
        meta.rms_energy = dsp.rms_energy
        meta.spectral_centroid = dsp.spectral_centroid
        meta.spectral_rolloff = dsp.spectral_rolloff
        meta.transients_per_sec = dsp.transients_per_sec
        meta.classified_by = f"gemma:{args.model}" if gemma_analysis else "rules+clap"

        db.upsert_records([meta], skip_existing=False)
        with db._connect() as conn:
            row = conn.execute("SELECT id FROM sfx WHERE path = ?", (meta.path,)).fetchone()
            if row:
                saved_id = int(row["id"])
                db.upsert_embeddings_batch([(saved_id, engine.model_name, int(audio_vec.shape[0]), embedding_to_bytes(audio_vec))])
        logger.info("Archivo guardado y catalogado en SQLite con ID=%s", saved_id)

    report = {
        "file": {
            "filename": meta.filename,
            "path": meta.path,
            "size_bytes": meta.size_bytes,
            "duration_secs": dsp.duration_secs,
            "detected_catid": meta.catid,
            "extracted_description": meta.description,
            "saved_id": saved_id,
        },
        "classification": {
            "Category": cat,
            "SubCategory": subcat,
            "audio_tags": merged_tags_str,
        },
        "acoustic_dsp": {
            "rms_energy": dsp.rms_energy,
            "spectral_centroid_hz": dsp.spectral_centroid,
            "spectral_rolloff_hz": dsp.spectral_rolloff,
            "transients_per_sec": dsp.transients_per_sec,
            "dsp_tags": dsp.audio_tags,
        },
        "clap_zero_shot_profile": clap_tags,
        "possible_descriptions": fast_descriptions,
        "gemma_descriptions": gemma_analysis if gemma_analysis else None,
        "similar_sounds_in_catalog": [
            {
                "id": s["id"],
                "similarity": s["similarity"],
                "filename": s["filename"],
                "category": s["category"],
                "subcategory": s["subcategory"],
                "description": s["description"],
                "duration_secs": s["duration_secs"],
            }
            for s in similar_sfx
        ],
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print("\n" + "=" * 85)
    print(f" INSPECCIÓN ACÚSTICA Y SEMÁNTICA: {meta.filename}")
    print("=" * 85)
    print(f"• Ruta:            {meta.path}")
    print(f"• Duración:        {dsp.duration_secs:.2f} s ({meta.size_bytes / 1024:.1f} KB)")
    print(f"• Categoría:       {cat}")
    print(f"• Subcategoría:    {subcat}")
    print(
        f"• Métricas DSP:    RMS={dsp.rms_energy:.4f} | Centroide={dsp.spectral_centroid:.1f} Hz | "
        f"Rolloff={dsp.spectral_rolloff:.1f} Hz | Transitorios/s={dsp.transients_per_sec:.2f}"
    )
    print(f"• Etiquetas DSP:   {', '.join(dsp.audio_tags)}")

    print("\n--- Perfil Acústico Zero-Shot (CLAP) ---")
    for t in clap_tags:
        print(f"  [{t['score']:6.3f}] {t['tag']:28s} -> {t['prompt']}")

    print("\n--- Posibles Descripciones (Síntesis Acústica) ---")
    for idx, desc in enumerate(fast_descriptions, start=1):
        print(f"  {idx}. {desc}")

    if gemma_analysis:
        print(f"\n--- Descripciones Generadas por Gemma ({args.model}) ---")
        for desc_es in gemma_analysis.get("Descriptions_ES", []):
            print(f"  [ES] {desc_es}")
        for desc_en in gemma_analysis.get("Descriptions_EN", []):
            print(f"  [EN] {desc_en}")
        if gemma_analysis.get("Suggested_UCS_Filename"):
            print(f"  [Nombre UCS sugerido] {gemma_analysis['Suggested_UCS_Filename']}")

    print(f"\n--- ¿A qué se parece en tu catálogo? (Top {len(similar_sfx)} de 6,717 sonidos) ---")
    for s in similar_sfx:
        print(
            f"  [sim={s['similarity']:.3f}] [ID {s['id']:4d}] ({s['duration_secs']:5.2f}s) "
            f"{s['category']} > {s['subcategory']}\n"
            f"              Desc: {s['description']} ({s['filename']})"
        )
    print("=" * 85 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

