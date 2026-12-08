"""Gestión de base de datos SQLite + FTS5 con respaldo automático previo a modificaciones."""

from __future__ import annotations

import math
import shutil
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

from src.config import BACKUP_DIR, DEFAULT_DB_PATH, setup_logging

logger = setup_logging("sfx_catalog.database")


@dataclass(slots=True)
class SFXRecord:
    """Representa un registro de efecto de sonido en el catálogo."""

    filename: str
    path: str
    size_bytes: int
    duration_secs: float
    catid: str = ""
    category: str = ""
    subcategory: str = ""
    description: str = ""
    vendor: str = ""
    library: str = ""
    audio_tags: str = ""
    rms_energy: float | None = None
    spectral_centroid: float | None = None
    spectral_rolloff: float | None = None
    transients_per_sec: float | None = None
    classified_by: str = ""
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convierte el registro a diccionario."""
        return asdict(self)


class SFXDatabase:
    """Gestor de base de datos SQLite con soporte FTS5 y backups obligatorios (Regla #1)."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH, backup_dir: Path | str = BACKUP_DIR) -> None:
        self.db_path = Path(db_path)
        self.backup_dir = Path(backup_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self._backed_up_in_session: bool = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def create_backup(self, reason: str = "pre_modify") -> Path | None:
        """Crea un backup consistente de la base SQLite antes de modificarla (Regla #1)."""
        if not self.db_path.exists() or self.db_path.stat().st_size == 0:
            return None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_path = self.backup_dir / f"{self.db_path.stem}_{reason}_{timestamp}.db"

        try:
            with closing(sqlite3.connect(self.db_path)) as src_conn, closing(
                sqlite3.connect(backup_path)
            ) as dst_conn:
                src_conn.backup(dst_conn)
            logger.info("Backup SQLite creado exitosamente en: %s", backup_path)
            self._backed_up_in_session = True
            return backup_path
        except sqlite3.Error as exc:
            logger.warning("Fallo backup vía API SQLite (%s); usando copia de archivo.", exc)
            shutil.copy2(self.db_path, backup_path)
            self._backed_up_in_session = True
            return backup_path

    def _ensure_backup_before_write(self, reason: str = "write") -> None:
        """Garantiza que exista un backup en la sesión actual antes de escribir."""
        if not self._backed_up_in_session:
            self.create_backup(reason=reason)

    def initialize_schema(self) -> None:
        """Inicializa las tablas sfx, sfx_fts (FTS5) y sfx_embeddings (Fase 4 futura)."""
        self._ensure_backup_before_write(reason="schema_init")

        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sfx (
                    id INTEGER PRIMARY KEY,
                    filename TEXT NOT NULL,
                    path TEXT NOT NULL UNIQUE,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    duration_secs REAL NOT NULL DEFAULT 0.0,
                    catid TEXT DEFAULT '',
                    category TEXT DEFAULT '',
                    subcategory TEXT DEFAULT '',
                    description TEXT DEFAULT '',
                    vendor TEXT DEFAULT '',
                    library TEXT DEFAULT '',
                    audio_tags TEXT DEFAULT '',
                    rms_energy REAL,
                    spectral_centroid REAL,
                    spectral_rolloff REAL,
                    transients_per_sec REAL,
                    classified_by TEXT DEFAULT '',
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_sfx_category ON sfx(category);
                CREATE INDEX IF NOT EXISTS idx_sfx_subcategory ON sfx(subcategory);
                CREATE INDEX IF NOT EXISTS idx_sfx_catid ON sfx(catid);
                CREATE INDEX IF NOT EXISTS idx_sfx_duration ON sfx(duration_secs);

                CREATE VIRTUAL TABLE IF NOT EXISTS sfx_fts USING fts5(
                    filename,
                    description,
                    category,
                    subcategory,
                    vendor,
                    library,
                    content='sfx',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS sfx_ai AFTER INSERT ON sfx BEGIN
                    INSERT INTO sfx_fts(rowid, filename, description, category, subcategory, vendor, library)
                    VALUES (new.id, new.filename, new.description, new.category, new.subcategory, new.vendor, new.library);
                END;

                CREATE TRIGGER IF NOT EXISTS sfx_ad AFTER DELETE ON sfx BEGIN
                    INSERT INTO sfx_fts(sfx_fts, rowid, filename, description, category, subcategory, vendor, library)
                    VALUES ('delete', old.id, old.filename, old.description, old.category, old.subcategory, old.vendor, old.library);
                END;

                CREATE TRIGGER IF NOT EXISTS sfx_au AFTER UPDATE ON sfx BEGIN
                    INSERT INTO sfx_fts(sfx_fts, rowid, filename, description, category, subcategory, vendor, library)
                    VALUES ('delete', old.id, old.filename, old.description, old.category, old.subcategory, old.vendor, old.library);
                    INSERT INTO sfx_fts(rowid, filename, description, category, subcategory, vendor, library)
                    VALUES (new.id, new.filename, new.description, new.category, new.subcategory, new.vendor, new.library);
                END;

                -- Preparado para Fase 4 (Embeddings semánticos sin rediseñar la base)
                CREATE TABLE IF NOT EXISTS sfx_embeddings (
                    sfx_id INTEGER PRIMARY KEY REFERENCES sfx(id) ON DELETE CASCADE,
                    model_name TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
        logger.info("Esquema SQLite + FTS5 inicializado correctamente en %s", self.db_path)

    def rebuild_fts(self) -> None:
        """Recrea y reconstruye el índice FTS5 a partir de la tabla sfx."""
        self._ensure_backup_before_write(reason="rebuild_fts")
        with self._connect() as conn:
            conn.execute("DROP TABLE IF EXISTS sfx_fts;")
        self.initialize_schema()
        with self._connect() as conn:
            conn.execute("INSERT INTO sfx_fts(sfx_fts) VALUES('rebuild');")
        logger.info("Índice FTS5 reconstruido exitosamente.")

    def get_existing_paths(self) -> set[str]:
        """Devuelve el conjunto de rutas de archivos ya catalogados para evitar reprocesamiento."""
        with self._connect() as conn:
            rows = conn.execute("SELECT path FROM sfx").fetchall()
            return {row["path"] for row in rows}

    def upsert_records(self, records: Iterable[SFXRecord], skip_existing: bool = True) -> int:
        """Inserta o actualiza un lote de registros SFX manteniendo FTS5 sincronizado."""
        record_list = list(records)
        valid_records = [
            record
            for record in record_list
            if math.isfinite(record.duration_secs) and record.duration_secs > 0
        ]
        rejected_count = len(record_list) - len(valid_records)
        if rejected_count:
            logger.warning(
                "Se omitieron %d registros con duración inválida o igual a cero.",
                rejected_count,
            )
        record_list = valid_records
        if not record_list:
            return 0

        self._ensure_backup_before_write(reason="upsert_batch")

        sql_skip = """
            INSERT OR IGNORE INTO sfx (
                filename, path, size_bytes, duration_secs,
                catid, category, subcategory, description,
                vendor, library, audio_tags, rms_energy,
                spectral_centroid, spectral_rolloff, transients_per_sec,
                classified_by, updated_at
            ) VALUES (
                :filename, :path, :size_bytes, :duration_secs,
                :catid, :category, :subcategory, :description,
                :vendor, :library, :audio_tags, :rms_energy,
                :spectral_centroid, :spectral_rolloff, :transients_per_sec,
                :classified_by, CURRENT_TIMESTAMP
            )
        """

        sql_upsert = """
            INSERT INTO sfx (
                filename, path, size_bytes, duration_secs,
                catid, category, subcategory, description,
                vendor, library, audio_tags, rms_energy,
                spectral_centroid, spectral_rolloff, transients_per_sec,
                classified_by, updated_at
            ) VALUES (
                :filename, :path, :size_bytes, :duration_secs,
                :catid, :category, :subcategory, :description,
                :vendor, :library, :audio_tags, :rms_energy,
                :spectral_centroid, :spectral_rolloff, :transients_per_sec,
                :classified_by, CURRENT_TIMESTAMP
            )
            ON CONFLICT(path) DO UPDATE SET
                size_bytes = excluded.size_bytes,
                duration_secs = excluded.duration_secs,
                catid = excluded.catid,
                category = CASE WHEN excluded.category != '' THEN excluded.category ELSE sfx.category END,
                subcategory = CASE WHEN excluded.subcategory != '' THEN excluded.subcategory ELSE sfx.subcategory END,
                description = excluded.description,
                vendor = excluded.vendor,
                library = excluded.library,
                audio_tags = CASE WHEN excluded.audio_tags != '' THEN excluded.audio_tags ELSE sfx.audio_tags END,
                rms_energy = COALESCE(excluded.rms_energy, sfx.rms_energy),
                spectral_centroid = COALESCE(excluded.spectral_centroid, sfx.spectral_centroid),
                spectral_rolloff = COALESCE(excluded.spectral_rolloff, sfx.spectral_rolloff),
                transients_per_sec = COALESCE(excluded.transients_per_sec, sfx.transients_per_sec),
                classified_by = CASE WHEN excluded.classified_by != '' THEN excluded.classified_by ELSE sfx.classified_by END,
                updated_at = CURRENT_TIMESTAMP
        """

        query = sql_skip if skip_existing else sql_upsert
        payloads = [rec.to_dict() for rec in record_list]

        with self._connect() as conn:
            cursor = conn.executemany(query, payloads)
            affected = cursor.rowcount if cursor.rowcount >= 0 else len(payloads)

        logger.info("Lote procesado en SQLite: %d registros insertados/actualizados.", affected)
        return affected

    def insert_record_with_embedding(
        self,
        record: SFXRecord,
        model_name: str,
        dimensions: int,
        embedding: bytes,
    ) -> int:
        """Inserta un sonido y su embedding en una sola transacción."""
        if not math.isfinite(record.duration_secs) or record.duration_secs <= 0:
            raise ValueError("No se puede catalogar un sonido sin duración válida.")
        self._ensure_backup_before_write(reason="upload_insert")
        payload = record.to_dict()

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO sfx (
                    filename, path, size_bytes, duration_secs,
                    catid, category, subcategory, description,
                    vendor, library, audio_tags, rms_energy,
                    spectral_centroid, spectral_rolloff, transients_per_sec,
                    classified_by, updated_at
                ) VALUES (
                    :filename, :path, :size_bytes, :duration_secs,
                    :catid, :category, :subcategory, :description,
                    :vendor, :library, :audio_tags, :rms_energy,
                    :spectral_centroid, :spectral_rolloff, :transients_per_sec,
                    :classified_by, CURRENT_TIMESTAMP
                )
                """,
                payload,
            )
            sfx_id = int(cursor.lastrowid)
            conn.execute(
                """
                INSERT INTO sfx_embeddings (sfx_id, model_name, dimensions, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (sfx_id, model_name, dimensions, embedding),
            )

        logger.info("Sonido y embedding de carga insertados en SQLite: %s", record.path)
        return sfx_id

    def update_classification(
        self,
        sfx_id: int,
        category: str,
        subcategory: str,
        audio_tags: str = "",
        classified_by: str = "gemma",
    ) -> None:
        """Actualiza la categoría, subcategoría y etiquetas de un sonido por ID."""
        self._ensure_backup_before_write(reason="update_classification")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sfx
                SET category = ?,
                    subcategory = ?,
                    audio_tags = CASE WHEN ? != '' THEN ? ELSE audio_tags END,
                    classified_by = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (category, subcategory, audio_tags, audio_tags, classified_by, sfx_id),
            )

    def update_classifications_batch(
        self,
        updates: Iterable[tuple[str, str, str, str, int]],
    ) -> int:
        """Actualiza en lote (category, subcategory, audio_tags, classified_by, id)."""
        update_list = list(updates)
        if not update_list:
            return 0
        self._ensure_backup_before_write(reason="batch_classification")
        with self._connect() as conn:
            cursor = conn.executemany(
                """
                UPDATE sfx
                SET category = ?,
                    subcategory = ?,
                    audio_tags = COALESCE(NULLIF(?, ''), audio_tags),
                    classified_by = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                update_list,
            )
            return cursor.rowcount if cursor.rowcount >= 0 else len(update_list)

    def update_acoustic_features_batch(
        self,
        updates: Iterable[tuple[float, float, float, float, str, int]],
    ) -> int:
        """Actualiza métricas acústicas en lote (rms, centroid, rolloff, transients, tags, id)."""
        update_list = list(updates)
        if not update_list:
            return 0
        self._ensure_backup_before_write(reason="batch_acoustics")
        with self._connect() as conn:
            cursor = conn.executemany(
                """
                UPDATE sfx
                SET rms_energy = ?,
                    spectral_centroid = ?,
                    spectral_rolloff = ?,
                    transients_per_sec = ?,
                    audio_tags = COALESCE(NULLIF(?, ''), audio_tags),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                update_list,
            )
            return cursor.rowcount if cursor.rowcount >= 0 else len(update_list)

    def fetch_unclassified(self, limit: int | None = None, target_classified_by: str | None = None) -> list[dict[str, Any]]:
        """Obtiene registros pendientes de clasificación o que requieran refinamiento con LLM."""
        sql = "SELECT * FROM sfx WHERE (category IS NULL OR category = '')"
        params: list[Any] = []
        if target_classified_by == "rules":
            sql = "SELECT * FROM sfx WHERE (category IS NULL OR category = '' OR classified_by IN ('rules', 'rules+clap'))"
        elif target_classified_by:
            sql = "SELECT * FROM sfx WHERE (category IS NULL OR category = '' OR classified_by = ?)"
            params.append(target_classified_by)
        sql += " ORDER BY id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def search_fts(
        self,
        match_query: str,
        category: str | None = None,
        max_duration: float | None = None,
        min_duration: float | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Ejecuta búsqueda FTS5 combinada con filtros opcionales de categoría y duración."""
        sql = """
            SELECT s.*, bm25(sfx_fts) AS rank
            FROM sfx_fts
            JOIN sfx s ON s.id = sfx_fts.rowid
            WHERE sfx_fts MATCH ? AND s.duration_secs > 0
        """
        params: list[Any] = [match_query]

        if category:
            sql += " AND s.category = ?"
            params.append(category)
        if max_duration is not None:
            sql += " AND s.duration_secs <= ?"
            params.append(max_duration)
        if min_duration is not None:
            sql += " AND s.duration_secs >= ?"
            params.append(min_duration)

        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def get_by_id(self, sfx_id: int) -> dict[str, Any] | None:
        """Obtiene un sonido del catálogo por su identificador."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sfx WHERE id = ?", (sfx_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_by_path(self, path: str) -> dict[str, Any] | None:
        """Obtiene un sonido del catálogo por su ruta completa."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sfx WHERE path = ?", (path,)).fetchone()
            return dict(row) if row is not None else None

    def search_by_category(
        self,
        category: str,
        subcategory: str | None = None,
        max_duration: float | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Filtra sonidos directamente por categoría y subcategoría."""
        sql = "SELECT * FROM sfx WHERE category = ? AND duration_secs > 0"
        params: list[Any] = [category]
        if subcategory:
            sql += " AND subcategory = ?"
            params.append(subcategory)
        if max_duration is not None:
            sql += " AND duration_secs <= ?"
            params.append(max_duration)
        sql += " ORDER BY filename ASC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def fetch_all(self) -> list[dict[str, Any]]:
        """Devuelve todos los registros del catálogo ordenados por ID."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM sfx ORDER BY id ASC").fetchall()
            return [dict(row) for row in rows]

    def fetch_unembedded_sfx(self, model_name: str, limit: int | None = None) -> list[dict[str, Any]]:
        """Devuelve los registros de sfx que aún no tienen embedding en sfx_embeddings para el modelo dado."""
        sql = """
            SELECT s.*
            FROM sfx s
            LEFT JOIN sfx_embeddings e ON e.sfx_id = s.id AND e.model_name = ?
            WHERE e.sfx_id IS NULL AND s.duration_secs > 0
            ORDER BY s.id ASC
        """
        params: list[Any] = [model_name]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def upsert_embeddings_batch(
        self,
        embeddings: Iterable[tuple[int, str, int, bytes]],
    ) -> int:
        """Inserta o actualiza un lote de embeddings (sfx_id, model_name, dimensions, embedding_blob)."""
        emb_list = list(embeddings)
        if not emb_list:
            return 0
        self._ensure_backup_before_write(reason="batch_embeddings")
        with self._connect() as conn:
            cursor = conn.executemany(
                """
                INSERT INTO sfx_embeddings (sfx_id, model_name, dimensions, embedding, created_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(sfx_id) DO UPDATE SET
                    model_name = excluded.model_name,
                    dimensions = excluded.dimensions,
                    embedding = excluded.embedding,
                    created_at = CURRENT_TIMESTAMP
                """,
                emb_list,
            )
            return cursor.rowcount if cursor.rowcount >= 0 else len(emb_list)

    def fetch_all_embeddings(
        self,
        model_name: str | None = None,
        category: str | None = None,
        max_duration: float | None = None,
        min_duration: float | None = None,
    ) -> list[dict[str, Any]]:
        """Devuelve los registros junto con su embedding binario para búsqueda semántica."""
        sql = """
            SELECT s.*, e.model_name, e.dimensions, e.embedding
            FROM sfx_embeddings e
            JOIN sfx s ON s.id = e.sfx_id
            WHERE s.duration_secs > 0
        """
        params: list[Any] = []
        if model_name:
            sql += " AND e.model_name = ?"
            params.append(model_name)
        if category:
            sql += " AND s.category = ?"
            params.append(category)
        if max_duration is not None:
            sql += " AND s.duration_secs <= ?"
            params.append(max_duration)
        if min_duration is not None:
            sql += " AND s.duration_secs >= ?"
            params.append(min_duration)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def get_stats(self) -> dict[str, Any]:
        """Devuelve estadísticas resumidas del catálogo en SQLite."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM sfx").fetchone()[0]
            classified = conn.execute(
                "SELECT COUNT(*) FROM sfx WHERE category IS NOT NULL AND category != ''"
            ).fetchone()[0]
            embedded = conn.execute("SELECT COUNT(*) FROM sfx_embeddings").fetchone()[0]
            acoustics = conn.execute("SELECT COUNT(*) FROM sfx WHERE rms_energy IS NOT NULL").fetchone()[0]
            categories = conn.execute(
                """
                SELECT category, COUNT(*) as count
                FROM sfx
                WHERE category IS NOT NULL AND category != ''
                GROUP BY category
                ORDER BY count DESC
                """
            ).fetchall()
            return {
                "total_files": total,
                "classified_files": classified,
                "unclassified_files": total - classified,
                "acoustic_analyzed_files": acoustics,
                "clap_embedded_files": embedded,
                "categories": {row["category"]: row["count"] for row in categories},
            }
