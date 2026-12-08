"""Script CLI para resolver un archivo JSON de cues de vídeo hacia archivos WAV y filtro FFmpeg."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.video_sfx import SFXVideoSelector
from src.config import DEFAULT_DB_PATH, setup_logging

logger = setup_logging("sfx_catalog.scripts.resolve_timeline")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resuelve una lista de cues de escena para un vídeo IA y prepara los archivos WAV."
    )
    parser.add_argument(
        "--input-cues",
        type=Path,
        required=True,
        help="Ruta del archivo JSON de entrada con la lista de cues de escena.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Carpeta destino donde se copiarán los WAV seleccionados y timeline_manifest.json.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Ruta de la base SQLite (por defecto: data/sfx.db).",
    )
    parser.add_argument(
        "--no-copy",
        action="store_false",
        dest="copy_files",
        default=True,
        help="Generar solo timeline_manifest.json sin copiar los archivos WAV físicos.",
    )
    parser.add_argument(
        "--allow-repeats",
        action="store_false",
        dest="avoid_repeats",
        default=True,
        help="Permitir que el mismo archivo de sonido se repita en múltiples cues.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.input_cues.exists():
        logger.error("No existe el archivo de cues: %s", args.input_cues)
        return 1

    raw_data = json.loads(args.input_cues.read_text(encoding="utf-8"))
    cues = raw_data.get("cues", raw_data) if isinstance(raw_data, dict) else raw_data

    selector = SFXVideoSelector(db_path=args.db_path, preload_clap=False)
    resolved = selector.resolve_timeline(cues=cues, avoid_repeats=args.avoid_repeats)
    manifest_path = selector.stage_assets_for_project(
        resolved_cues=resolved,
        output_dir=args.output_dir,
        copy_files=args.copy_files,
    )
    print(f"Manifiesto generado en: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

