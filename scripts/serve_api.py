"""Script CLI para iniciar el servidor HTTP REST de SFX Catalog Intelligence (Fase 6)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.http_server import run_http_server
from src.api.video_sfx import SFXVideoSelector
from src.config import DEFAULT_DB_PATH, DEFAULT_UPLOAD_ROOT


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inicia la API HTTP REST local para integración con pipelines de vídeo IA."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host local (por defecto: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Puerto HTTP (por defecto: 8765).")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Ruta de la base SQLite (por defecto: data/sfx.db).",
    )
    parser.add_argument(
        "--upload-root",
        type=Path,
        default=DEFAULT_UPLOAD_ROOT,
        help=r"Carpeta raíz para sonidos cargados (por defecto: E:\IA\SFX).",
    )
    parser.add_argument(
        "--preload-clap",
        action="store_true",
        default=True,
        help="Precargar el modelo CLAP en la GPU Radeon 890M al iniciar el servidor.",
    )
    parser.add_argument(
        "--no-preload-clap",
        action="store_false",
        dest="preload_clap",
        help="Cargar CLAP bajo demanda en la primera consulta semántica.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selector = SFXVideoSelector(db_path=args.db_path, preload_clap=args.preload_clap)
    run_http_server(selector=selector, host=args.host, port=args.port, upload_root=args.upload_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

