"""SDK de selección inteligente de SFX y armado de timelines para pipelines de vídeo IA."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.config import DEFAULT_DB_PATH, setup_logging
from src.database.db import SFXDatabase

logger = setup_logging("sfx_catalog.api.video_sfx")


@dataclass(slots=True)
class SceneCue:
    """Define una necesidad sonora dentro de la línea de tiempo de un vídeo IA."""

    prompt: str
    timestamp_secs: float = 0.0
    category: str | None = None
    min_duration: float | None = None
    max_duration: float | None = None
    target_duration: float | None = None
    volume: float = 1.0
    cue_id: str = ""
    mode: str = "hybrid"


@dataclass(slots=True)
class ResolvedCue:
    """Resultado de asignar un archivo de audio real a un SceneCue."""

    cue_id: str
    prompt: str
    timestamp_secs: float
    volume: float
    sfx_id: int
    filename: str
    path: str
    duration_secs: float
    category: str
    subcategory: str
    description: str
    audio_tags: str
    score: float
    staged_path: str | None = None
    alternatives: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serializa el cue resuelto a diccionario."""
        return asdict(self)


class SFXVideoSelector:
    """
    Motor de selección de SFX para automatización de vídeo.
    Mantiene la conexión SQLite y el modelo CLAP en memoria para resolver múltiples escenas rápido.
    """

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        preload_clap: bool = False,
        device: str | None = None,
    ) -> None:
        self.db = SFXDatabase(db_path=db_path)
        self._device = device
        self._clap_engine: Any = None
        if preload_clap:
            self._get_clap_engine()

    def _get_clap_engine(self) -> Any:
        if self._clap_engine is None:
            from src.audio.clap_engine import CLAPEngine

            self._clap_engine = CLAPEngine(device=self._device)
        return self._clap_engine

    def get_clap_engine(self) -> Any:
        """Devuelve la instancia CLAP compartida, cargándola de forma diferida."""
        return self._get_clap_engine()

    @staticmethod
    def _to_fts_query(raw_query: str) -> str:
        if any(op in raw_query for op in ("AND", "OR", "NOT", '"', "*")):
            return raw_query
        tokens = [
            re.sub(r"[^\w]", "", t)
            for t in raw_query.split()
            if len(re.sub(r"[^\w]", "", t)) >= 2
        ]
        return " OR ".join(tokens) if tokens else raw_query

    def select_sfx(
        self,
        prompt: str,
        category: str | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        target_duration: float | None = None,
        mode: str = "hybrid",
        limit: int = 5,
        exclude_ids: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Busca y puntúa los mejores efectos de sonido para un prompt de escena.

        Modos soportados:
        - 'fts': Búsqueda léxica rápida mediante SQLite FTS5.
        - 'semantic': Similitud acústica Text-to-Audio mediante embeddings CLAP (512-d).
        - 'hybrid': Reciprocal Rank Fusion (FTS5 + CLAP) + ajuste por duración objetivo.
        """
        excluded = exclude_ids or set()
        pool_size = max(limit * 4, 30)

        fts_hits: list[dict[str, Any]] = []
        if mode in ("fts", "hybrid"):
            fts_q = self._to_fts_query(prompt)
            try:
                fts_hits = self.db.search_fts(
                    match_query=fts_q,
                    category=category,
                    max_duration=max_duration,
                    min_duration=min_duration,
                    limit=pool_size,
                )
            except Exception as exc:
                logger.warning("Consulta FTS5 falló para '%s' (%s); continuando con fallback.", prompt, exc)

        clap_hits: list[dict[str, Any]] = []
        if mode in ("semantic", "hybrid"):
            from src.audio.clap_engine import search_by_clap_similarity

            engine = self._get_clap_engine()
            clap_hits = search_by_clap_similarity(
                db=self.db,
                engine=engine,
                query_text=prompt,
                category=category,
                max_duration=max_duration,
                min_duration=min_duration,
                limit=pool_size,
            )

        # Fusión de candidatos y cálculo de score
        scores: dict[int, float] = {}
        items_by_id: dict[int, dict[str, Any]] = {}
        k = 60.0

        for rank_idx, item in enumerate(fts_hits):
            sid = int(item["id"])
            if sid in excluded:
                continue
            scores[sid] = scores.get(sid, 0.0) + (1.0 / (k + rank_idx + 1))
            items_by_id[sid] = dict(item)

        for rank_idx, item in enumerate(clap_hits):
            sid = int(item["id"])
            if sid in excluded:
                continue
            sim = float(item.get("similarity", 0.0))
            scores[sid] = scores.get(sid, 0.0) + (1.25 / (k + rank_idx + 1)) + (sim * 0.02)
            if sid in items_by_id:
                items_by_id[sid]["similarity"] = sim
            else:
                items_by_id[sid] = dict(item)

        # Penalización suave si se pidió una duración objetivo específica (target_duration)
        if target_duration is not None and target_duration > 0:
            for sid, item in items_by_id.items():
                dur = float(item.get("duration_secs", 0.0))
                diff_ratio = abs(dur - target_duration) / max(1.0, target_duration)
                bonus = max(0.0, 0.005 * (1.0 - min(1.0, diff_ratio)))
                scores[sid] += bonus

        ranked_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:limit]
        results: list[dict[str, Any]] = []
        for sid in ranked_ids:
            entry = items_by_id[sid]
            entry["score"] = round(scores[sid], 5)
            results.append(entry)

        return results

    def resolve_timeline(
        self,
        cues: list[SceneCue | dict[str, Any]],
        avoid_repeats: bool = True,
        alternatives_count: int = 2,
    ) -> list[ResolvedCue]:
        """
        Resuelve una lista secuencial de cues de escena para un guion o línea de tiempo de vídeo.
        Si avoid_repeats=True, evita repetir el mismo archivo de sonido en escenas distintas.
        """
        used_ids: set[int] = set()
        resolved_list: list[ResolvedCue] = []

        for idx, raw_cue in enumerate(cues, start=1):
            cue = raw_cue if isinstance(raw_cue, SceneCue) else SceneCue(**raw_cue)
            cue_id = cue.cue_id or f"cue_{idx:02d}"

            candidates = self.select_sfx(
                prompt=cue.prompt,
                category=cue.category,
                min_duration=cue.min_duration,
                max_duration=cue.max_duration,
                target_duration=cue.target_duration,
                mode=cue.mode,
                limit=max(1, 1 + alternatives_count),
                exclude_ids=used_ids if avoid_repeats else None,
            )

            if not candidates and avoid_repeats:
                candidates = self.select_sfx(
                    prompt=cue.prompt,
                    category=cue.category,
                    min_duration=cue.min_duration,
                    max_duration=cue.max_duration,
                    target_duration=cue.target_duration,
                    mode=cue.mode,
                    limit=max(1, 1 + alternatives_count),
                    exclude_ids=None,
                )

            if not candidates:
                logger.warning("No se encontraron candidatos para el cue '%s' (%s)", cue_id, cue.prompt)
                continue

            best = candidates[0]
            best_id = int(best["id"])
            if avoid_repeats:
                used_ids.add(best_id)

            alts = [
                {
                    "id": int(c["id"]),
                    "filename": c["filename"],
                    "path": c["path"],
                    "duration_secs": c["duration_secs"],
                    "score": c.get("score", 0.0),
                }
                for c in candidates[1 : 1 + alternatives_count]
            ]

            resolved_list.append(
                ResolvedCue(
                    cue_id=cue_id,
                    prompt=cue.prompt,
                    timestamp_secs=float(cue.timestamp_secs),
                    volume=float(cue.volume),
                    sfx_id=best_id,
                    filename=best["filename"],
                    path=best["path"],
                    duration_secs=float(best["duration_secs"]),
                    category=best.get("category", ""),
                    subcategory=best.get("subcategory", ""),
                    description=best.get("description", ""),
                    audio_tags=best.get("audio_tags", ""),
                    score=float(best.get("score", 0.0)),
                    alternatives=alts,
                )
            )

        return resolved_list

    @staticmethod
    def build_ffmpeg_mix_filter(resolved_cues: list[ResolvedCue]) -> str:
        """
        Genera la expresión -filter_complex de FFmpeg (adelay + volume + amix)
        para mezclar los efectos de sonido en los timestamps exactos del vídeo.
        """
        if not resolved_cues:
            return ""

        filter_parts: list[str] = []
        mix_labels: list[str] = []

        for idx, cue in enumerate(resolved_cues):
            delay_ms = max(0, int(round(cue.timestamp_secs * 1000)))
            vol = round(cue.volume, 3)
            label = f"[sfx{idx}]"
            filter_parts.append(f"[{idx}:a]volume={vol},adelay={delay_ms}|{delay_ms}{label}")
            mix_labels.append(label)

        amix = f"{''.join(mix_labels)}amix=inputs={len(resolved_cues)}:dropout_transition=0:normalize=0[sfx_out]"
        filter_parts.append(amix)
        return ";".join(filter_parts)

    def stage_assets_for_project(
        self,
        resolved_cues: list[ResolvedCue],
        output_dir: Path | str,
        copy_files: bool = True,
    ) -> Path:
        """
        Prepara una carpeta de proyecto para un pipeline de vídeo:
        - Copia opcionalmente los archivos WAV seleccionados con nombres ordenados por timestamp.
        - Genera timeline_manifest.json con rutas, metadatos y el comando/filtro FFmpeg listo.
        """
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        for idx, cue in enumerate(resolved_cues, start=1):
            src_path = Path(cue.path)
            if copy_files and src_path.exists():
                safe_id = re.sub(r"[^\w\-]", "_", cue.cue_id)
                ts_label = f"{int(cue.timestamp_secs // 60):02d}m{cue.timestamp_secs % 60:05.2f}s".replace(".", "_")
                dst_name = f"{idx:02d}_{ts_label}_{safe_id}_{cue.sfx_id}{src_path.suffix}"
                dst_path = target_dir / dst_name
                shutil.copy2(src_path, dst_path)
                cue.staged_path = str(dst_path.resolve())

        manifest = {
            "total_cues": len(resolved_cues),
            "ffmpeg_filter_complex": self.build_ffmpeg_mix_filter(resolved_cues),
            "cues": [c.to_dict() for c in resolved_cues],
        }
        manifest_path = target_dir / "timeline_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Assets de proyecto preparados (%d cues) en %s", len(resolved_cues), target_dir)
        return manifest_path

