"""Tests unitarios e integrales para los módulos principales de SFX Catalog Intelligence."""

from __future__ import annotations

import json
import math
import sqlite3
import struct
import tempfile
import threading
import unittest
import urllib.request
import wave
from contextlib import closing
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from pathlib import Path

from src.api.http_server import create_handler
from src.api.video_sfx import SFXVideoSelector
from src.api.upload import UploadValidationError, process_uploaded_audio
from src.audio.analyzer import analyze_wav_file
from src.audio.metadata import extract_file_metadata, iter_audio_files, parse_ucs_filename, parse_wav_duration
from src.classifiers.sfx_classifier import classify_by_rules
from src.database.db import SFXDatabase, SFXRecord
from src.exporters.json_exporter import export_db_to_json, import_json_to_db
from src.llm.gemma_client import GemmaClient
from scripts.scan_library import main as scan_library_main


def _create_sine_wav(path: Path, duration_secs: float = 1.5, freq_hz: float = 440.0, sample_rate: int = 44100) -> None:
    """Crea un archivo WAV PCM de 16 bits válido para pruebas."""
    num_samples = int(duration_secs * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            sample = int(16000 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))


class _FakeCLAPEngine:
    model_name = "test-clap-model"

    def encode_single_audio_detailed(self, audio_path: Path, top_k_tags: int = 5):
        import numpy as np

        return np.ones(512, dtype=np.float32), [
            {"tag": "cinematic-riser-buildup", "prompt": "A cinematic riser", "score": 0.91}
        ][:top_k_tags]


class _FakeGemmaClient:
    def __init__(self, available: bool = True) -> None:
        self.available = available

    def is_available(self) -> bool:
        return self.available

    def describe_audio_from_analysis(self, **kwargs):
        return {
            "Category": "SFX - Cinematic & Transitions",
            "SubCategory": "Epic & Cinematic Risers",
            "Descriptions_EN": ["A rising cinematic sound effect."],
            "Suggested_UCS_Filename": "DSGNRise_Test Riser_SFX Catalog_Uploads.wav",
        }


class TestSFXCatalogCore(unittest.TestCase):
    """Pruebas para base de datos, backups, FTS5, metadatos, análisis acústico y clasificación."""

    def test_ucs_filename_parsing(self) -> None:
        stem = "DSGNRise_Bell Calling, Low Rising, Reverse Scan Edge_Ocular Sounds_Epic RIsers_The Complete Risers Collection"
        parsed = parse_ucs_filename(stem)
        self.assertEqual(parsed["catid"], "DSGNRise")
        self.assertEqual(parsed["description"], "Bell Calling, Low Rising, Reverse Scan Edge")
        self.assertEqual(parsed["vendor"], "Ocular Sounds")
        self.assertIn("Epic RIsers", parsed["library"])

    def test_wav_duration_and_acoustic_analyzer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "DSGNImpt_Deep Sub Hit_Ocular Sounds_Deep Impacts.wav"
            _create_sine_wav(wav_path, duration_secs=2.0, freq_hz=880.0)

            dur = parse_wav_duration(wav_path)
            self.assertAlmostEqual(dur, 2.0, places=2)

            meta = extract_file_metadata(wav_path)
            self.assertEqual(meta.catid, "DSGNImpt")
            self.assertAlmostEqual(meta.duration_secs, 2.0, places=2)

            features = analyze_wav_file(wav_path)
            self.assertAlmostEqual(features.duration_secs, 2.0, places=2)
            self.assertGreater(features.rms_energy, 0.2)
            self.assertGreater(features.spectral_centroid, 500.0)
            self.assertIn("short-sfx", features.audio_tags)

    def test_classification_hierarchy_and_steampunk_motor_riser_rule(self) -> None:
        cat, subcat = classify_by_rules(
            filename="Steampunk Motor Launch Riser.wav",
            description="Granular Steampunk Motor Launch Riser",
            catid="DSGNRise",
            library="Epic Risers",
        )
        self.assertEqual(cat, "SFX - Vehicle / Automotive")
        self.assertEqual(subcat, "Processed & Cinematic Transitions")

        cat2, subcat2 = classify_by_rules(
            filename="SCIShip_Spaceship Flyby.wav",
            description="Massive Spaceship Thruster Pass",
            catid="SCIShip",
            library="Sounds of Spaceships",
        )
        self.assertEqual(cat2, "SFX - Sci-Fi & Futuristic")
        self.assertEqual(subcat2, "Spaceships, Thrusters & Flybys")

    def test_database_backup_fts5_and_json_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "sfx_test.db"
            backup_dir = tmp_dir / "backups"
            json_path = tmp_dir / "catalog.json"

            db = SFXDatabase(db_path=db_path, backup_dir=backup_dir)
            db.initialize_schema()

            records = [
                SFXRecord(
                    filename="DSGNRise_Spaceship Riser.wav",
                    path=str(tmp_dir / "a.wav"),
                    size_bytes=102400,
                    duration_secs=4.5,
                    catid="DSGNRise",
                    category="SFX - Cinematic & Transitions",
                    subcategory="Epic & Cinematic Risers",
                    description="Futuristic mechanical spaceship riser",
                    vendor="Ocular Sounds",
                    library="Epic Risers",
                ),
                SFXRecord(
                    filename="DSGNImpt_Deep Boom.wav",
                    path=str(tmp_dir / "b.wav"),
                    size_bytes=51200,
                    duration_secs=2.1,
                    catid="DSGNImpt",
                    category="SFX - Cinematic & Impacts",
                    subcategory="Deep Impacts & Hits",
                    description="Low sub cinematic impact hit",
                    vendor="Ocular Sounds",
                    library="Deep Impacts",
                ),
            ]
            inserted = db.upsert_records(records)
            self.assertEqual(inserted, 2)

            # Nueva instancia sobre base existente debe generar backup automático al modificar (Regla #1)
            db2 = SFXDatabase(db_path=db_path, backup_dir=backup_dir)
            db2.update_classification(
                sfx_id=1,
                category="SFX - Sci-Fi & Futuristic",
                subcategory="Processed & Cinematic Transitions",
                audio_tags="riser, spaceship, mechanical",
                classified_by="test",
            )
            backups = list(backup_dir.glob("*.db"))
            self.assertGreaterEqual(len(backups), 1)

            # Verificar búsqueda FTS5 sincronizada por trigger UPDATE
            fts_hits = db2.search_fts("spaceship AND riser")
            self.assertEqual(len(fts_hits), 1)
            self.assertEqual(fts_hits[0]["category"], "SFX - Sci-Fi & Futuristic")

            # Verificar filtro por duración (< 3 segundos)
            short_impacts = db2.search_fts("impact", max_duration=3.0)
            self.assertEqual(len(short_impacts), 1)
            self.assertEqual(short_impacts[0]["filename"], "DSGNImpt_Deep Boom.wav")

            # Verificar exportación e importación JSON
            count_exported = export_db_to_json(db2, json_path=json_path)
            self.assertEqual(count_exported, 2)
            self.assertTrue(json_path.exists())

            db3 = SFXDatabase(db_path=tmp_dir / "imported.db", backup_dir=backup_dir)
            db3.initialize_schema()
            count_imported = import_json_to_db(db3, json_path=json_path)
            self.assertEqual(count_imported, 2)

    def test_zero_duration_records_are_rejected_and_hidden_from_searches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db = SFXDatabase(db_path=tmp_dir / "zero_duration.db", backup_dir=tmp_dir / "backups")
            db.initialize_schema()
            valid = SFXRecord(
                filename="spaceship valid.wav",
                path=str(tmp_dir / "valid.wav"),
                size_bytes=100,
                duration_secs=0.25,
                category="SFX - Test",
                description="spaceship valid",
            )
            invalid = SFXRecord(
                filename="spaceship invalid.wav",
                path=str(tmp_dir / "invalid.wav"),
                size_bytes=100,
                duration_secs=0.0,
                category="SFX - Test",
                description="spaceship invalid",
            )
            self.assertEqual(db.upsert_records([valid, invalid]), 1)

            with closing(sqlite3.connect(db.db_path)) as connection, connection:
                connection.execute(
                    """
                    INSERT INTO sfx (filename, path, size_bytes, duration_secs, category, description)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        invalid.filename,
                        invalid.path,
                        invalid.size_bytes,
                        invalid.duration_secs,
                        invalid.category,
                        invalid.description,
                    ),
                )
                invalid_id = connection.execute(
                    "SELECT id FROM sfx WHERE path = ?", (invalid.path,)
                ).fetchone()[0]

            db.upsert_embeddings_batch(
                [
                    (int(db.get_by_path(valid.path)["id"]), "test-model", 1, b"\x00"),
                    (invalid_id, "test-model", 1, b"\x00"),
                ]
            )

            self.assertEqual([item["path"] for item in db.search_fts("spaceship")], [valid.path])
            self.assertEqual(
                [item["path"] for item in db.search_by_category("SFX - Test")],
                [valid.path],
            )
            self.assertEqual(
                [item["path"] for item in db.fetch_all_embeddings("test-model")],
                [valid.path],
            )
            with self.assertRaisesRegex(ValueError, "duración válida"):
                db.insert_record_with_embedding(invalid, "test-model", 1, b"\x00")

    def test_library_scan_skips_audio_without_valid_duration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            library = tmp_dir / "library"
            library.mkdir()
            _create_sine_wav(library / "valid.wav", duration_secs=1.0)
            _create_sine_wav(library / "empty.wav", duration_secs=0.0)

            def create_database(db_path: Path) -> SFXDatabase:
                return SFXDatabase(db_path=db_path, backup_dir=tmp_dir / "backups")

            with patch("scripts.scan_library.SFXDatabase", side_effect=create_database):
                result = scan_library_main(
                    [
                        "--library-path",
                        str(library),
                        "--db-path",
                        str(tmp_dir / "scan.db"),
                        "--json-path",
                        str(tmp_dir / "catalog.json"),
                    ]
                )
            self.assertEqual(result, 0)
            db = SFXDatabase(db_path=tmp_dir / "scan.db", backup_dir=tmp_dir / "backups")
            records = db.fetch_all()
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["filename"], "valid.wav")

    def test_semantic_search_returns_clap_similarity_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            selector = SFXVideoSelector(db_path=Path(tmp) / "semantic.db", preload_clap=False)
            clap_results = [
                {
                    "id": 7,
                    "filename": "water_drops.wav",
                    "path": str(Path(tmp) / "water_drops.wav"),
                    "duration_secs": 1.5,
                    "similarity": 0.7234,
                }
            ]

            with (
                patch.object(selector, "get_clap_engine", return_value=object()),
                patch(
                    "src.audio.clap_engine.search_by_clap_similarity",
                    return_value=clap_results,
                ) as clap_search,
            ):
                results = selector.select_sfx("gotas de agua", mode="semantic", limit=5)

            self.assertEqual(results[0]["similarity"], 0.7234)
            self.assertIn("score", results[0])
            self.assertEqual(clap_search.call_args.kwargs["query_text"], "gotas de agua")

    def test_gemma_json_extraction(self) -> None:
        raw_response = """<think>Analyzing sound function...</think>
        ```json
        [{"id": 10, "Category": "SFX - Vehicle / Automotive", "SubCategory": "Processed & Cinematic Transitions", "Tags": "riser, motor"}]
        ```"""
        parsed = GemmaClient._extract_json_array(raw_response)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["id"], 10)
        self.assertEqual(parsed[0]["Category"], "SFX - Vehicle / Automotive")

    def test_clap_waveform_and_embeddings_storage(self) -> None:
        import numpy as np
        from src.audio.clap_engine import bytes_to_embedding, embedding_to_bytes, load_wav_48k_mono

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wav_path = tmp_dir / "test_44k.wav"
            _create_sine_wav(wav_path, duration_secs=1.0, freq_hz=440.0, sample_rate=44100)

            arr_48k = load_wav_48k_mono(wav_path)
            self.assertEqual(arr_48k.dtype, np.float32)
            self.assertAlmostEqual(len(arr_48k), 48000, delta=50)

            vec = np.ones(512, dtype=np.float32)
            blob = embedding_to_bytes(vec)
            restored = bytes_to_embedding(blob)
            self.assertEqual(restored.shape, (512,))
            self.assertAlmostEqual(float(np.linalg.norm(restored)), 1.0, places=5)

            db = SFXDatabase(db_path=tmp_dir / "emb.db", backup_dir=tmp_dir / "backups")
            db.initialize_schema()
            db.upsert_records(
                [
                    SFXRecord(
                        filename="test_44k.wav",
                        path=str(wav_path),
                        size_bytes=88244,
                        duration_secs=1.0,
                        catid="DSGNRise",
                    )
                ]
            )
            unemb = db.fetch_unembedded_sfx("laion/clap-htsat-unfused")
            self.assertEqual(len(unemb), 1)

            db.upsert_embeddings_batch([(1, "laion/clap-htsat-unfused", 512, blob)])
            unemb_after = db.fetch_unembedded_sfx("laion/clap-htsat-unfused")
            self.assertEqual(len(unemb_after), 0)
            all_embs = db.fetch_all_embeddings("laion/clap-htsat-unfused")
            self.assertEqual(len(all_embs), 1)

    def test_video_sfx_selector_and_timeline_staging(self) -> None:
        from src.api.video_sfx import SceneCue, SFXVideoSelector

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "video_test.db"
            wav1 = tmp_dir / "riser1.wav"
            wav2 = tmp_dir / "impact1.wav"
            _create_sine_wav(wav1, duration_secs=3.0)
            _create_sine_wav(wav2, duration_secs=1.5)

            db = SFXDatabase(db_path=db_path, backup_dir=tmp_dir / "backups")
            db.initialize_schema()
            db.upsert_records(
                [
                    SFXRecord(
                        filename="DSGNRise_Spaceship Riser.wav",
                        path=str(wav1),
                        size_bytes=1000,
                        duration_secs=3.0,
                        catid="DSGNRise",
                        category="SFX - Cinematic & Transitions",
                        subcategory="Epic & Cinematic Risers",
                        description="Futuristic mechanical spaceship riser",
                    ),
                    SFXRecord(
                        filename="DSGNImpt_Deep Boom.wav",
                        path=str(wav2),
                        size_bytes=1000,
                        duration_secs=1.5,
                        catid="DSGNImpt",
                        category="SFX - Cinematic & Impacts",
                        subcategory="Deep Impacts & Hits",
                        description="Heavy deep cinematic bass impact",
                    ),
                ]
            )

            selector = SFXVideoSelector(db_path=db_path, preload_clap=False)
            cues = [
                SceneCue(prompt="spaceship riser", timestamp_secs=0.5, mode="fts", cue_id="intro_riser"),
                SceneCue(prompt="deep bass impact", timestamp_secs=3.5, max_duration=2.0, mode="fts", cue_id="drop_hit"),
            ]
            resolved = selector.resolve_timeline(cues, avoid_repeats=True)
            self.assertEqual(len(resolved), 2)
            self.assertEqual(resolved[0].cue_id, "intro_riser")
            self.assertEqual(resolved[1].cue_id, "drop_hit")
            self.assertNotEqual(resolved[0].sfx_id, resolved[1].sfx_id)

            stage_dir = tmp_dir / "staged_project"
            manifest_path = selector.stage_assets_for_project(resolved, output_dir=stage_dir, copy_files=True)
            self.assertTrue(manifest_path.exists())
            staged_wavs = list(stage_dir.glob("*.wav"))
            self.assertEqual(len(staged_wavs), 2)

    def test_uploaded_audio_is_categorized_named_and_stored_with_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db = SFXDatabase(db_path=tmp_dir / "upload.db", backup_dir=tmp_dir / "backups")
            db.initialize_schema()
            upload_root = tmp_dir / "library"
            source = tmp_dir / "source.wav"
            _create_sine_wav(source)

            first = process_uploaded_audio(
                source,
                "source.wav",
                db,
                _FakeCLAPEngine(),
                upload_root,
                _FakeGemmaClient(),
            )
            self.assertEqual(first["filename"], "DSGNRise_Test Riser_SFX Catalog_Uploads.wav")
            self.assertEqual(first["category"], "SFX - Cinematic & Transitions")
            self.assertTrue(Path(first["path"]).is_file())
            self.assertTrue(first["gemma_used"])

            stored = db.get_by_id(first["id"])
            self.assertEqual(stored["path"], first["path"])
            self.assertEqual(len(db.fetch_all_embeddings("test-clap-model")), 1)

            second_source = tmp_dir / "source-2.wav"
            _create_sine_wav(second_source, freq_hz=220.0)
            second = process_uploaded_audio(
                second_source,
                "source.wav",
                db,
                _FakeCLAPEngine(),
                upload_root,
                _FakeGemmaClient(),
            )
            self.assertEqual(second["filename"], "DSGNRise_Test Riser (02)_SFX Catalog_Uploads.wav")
            self.assertNotEqual(first["path"], second["path"])

    def test_uploaded_audio_uses_clap_rules_when_gemma_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db = SFXDatabase(db_path=tmp_dir / "fallback.db", backup_dir=tmp_dir / "backups")
            db.initialize_schema()
            source = tmp_dir / "riser.wav"
            _create_sine_wav(source)

            result = process_uploaded_audio(
                source,
                "riser.wav",
                db,
                _FakeCLAPEngine(),
                tmp_dir / "library",
                _FakeGemmaClient(available=False),
            )
            self.assertFalse(result["gemma_used"])
            self.assertEqual(result["category"], "SFX - Cinematic & Transitions")
            self.assertTrue(Path(result["path"]).is_file())

    def test_audio_scanner_ignores_upload_staging_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            upload_root = Path(tmp)
            staged_audio = upload_root / ".incoming" / "upload-123" / "unfinished.wav"
            staged_audio.parent.mkdir(parents=True)
            _create_sine_wav(staged_audio)
            self.assertEqual(list(iter_audio_files(upload_root)), [])

    def test_upload_rejects_audio_with_zero_duration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            source = tmp_dir / "empty.wav"
            _create_sine_wav(source, duration_secs=0.0)
            destination_root = tmp_dir / "library"
            db = SFXDatabase(db_path=tmp_dir / "upload.db", backup_dir=tmp_dir / "backups")

            with self.assertRaisesRegex(UploadValidationError, "duración del audio"):
                process_uploaded_audio(
                    source,
                    source.name,
                    db,
                    _FakeCLAPEngine(),
                    destination_root,
                    _FakeGemmaClient(),
                )

            self.assertTrue(source.exists())
            self.assertFalse(destination_root.exists())

    def test_upload_rejects_unsupported_audio_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db = SFXDatabase(db_path=tmp_dir / "invalid.db", backup_dir=tmp_dir / "backups")
            with self.assertRaises(UploadValidationError):
                process_uploaded_audio(
                    tmp_dir / "not-audio.bin",
                    "not-audio.exe",
                    db,
                    _FakeCLAPEngine(),
                    tmp_dir / "library",
                    _FakeGemmaClient(),
                )
            self.assertFalse((tmp_dir / "library").exists())

    def test_local_upload_endpoint_accepts_multipart_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            source = tmp_dir / "request.wav"
            _create_sine_wav(source)
            db = SFXDatabase(db_path=tmp_dir / "http_upload.db", backup_dir=tmp_dir / "backups")
            db.initialize_schema()
            selector = SFXVideoSelector(db_path=db.db_path, preload_clap=False)
            selector.db.backup_dir = tmp_dir / "backups"
            upload_root = tmp_dir / "library"
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                create_handler(selector, upload_root, gemma_client=_FakeGemmaClient()),
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            boundary = "----SFXCatalogUploadBoundary"
            audio_bytes = source.read_bytes()
            body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="../../request.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode("ascii") + audio_bytes + f"\r\n--{boundary}--\r\n".encode("ascii")
            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/upload",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            try:
                from unittest.mock import patch

                with patch.object(selector, "get_clap_engine", return_value=_FakeCLAPEngine()):
                    try:
                        response = urllib.request.urlopen(request)
                    except urllib.error.HTTPError as exc:
                        self.fail(f"Upload returned HTTP {exc.code}: {exc.read().decode('utf-8')}")
                    with response:
                        result = json.loads(response.read())
                        self.assertEqual(response.status, 201)
                    uploaded_path = Path(result["path"])
                    self.assertTrue(uploaded_path.is_file())
                    self.assertTrue(uploaded_path.is_relative_to(upload_root.resolve()))
                self.assertIsNotNone(selector.db.get_by_id(result["id"]))
            finally:
                server.shutdown()
                server.server_close()

    def test_local_web_app_search_and_audio_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wav_path = tmp_dir / "spaceship_riser.wav"
            _create_sine_wav(wav_path, duration_secs=1.0)
            db = SFXDatabase(db_path=tmp_dir / "web_test.db", backup_dir=tmp_dir / "backups")
            db.initialize_schema()
            db.upsert_records(
                [
                    SFXRecord(
                        filename=wav_path.name,
                        path=str(wav_path),
                        size_bytes=wav_path.stat().st_size,
                        duration_secs=1.0,
                        category="SFX - Sci-Fi & Futuristic",
                        subcategory="Spaceships & Risers",
                        description="Futuristic spaceship launch riser",
                    )
                ]
            )

            selector = SFXVideoSelector(db_path=db.db_path, preload_clap=False)
            server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(selector))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(f"{base_url}/app") as response:
                    self.assertIn(b"Encuentra el sonido.", response.read())

                with urllib.request.urlopen(f"{base_url}/health") as response:
                    health = json.loads(response.read())
                    self.assertIs(health["capabilities"]["upload"], True)

                with urllib.request.urlopen(f"{base_url}/search?q=spaceship+riser&mode=fts") as response:
                    results = json.loads(response.read())["results"]
                    self.assertEqual(len(results), 1)
                    self.assertEqual(results[0]["id"], 1)

                request = urllib.request.Request(
                    f"{base_url}/audio/1",
                    headers={"Range": "bytes=0-9"},
                )
                with urllib.request.urlopen(request) as response:
                    self.assertEqual(response.status, 206)
                    self.assertEqual(response.headers["Content-Range"], f"bytes 0-9/{wav_path.stat().st_size}")
                    self.assertEqual(len(response.read()), 10)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()

