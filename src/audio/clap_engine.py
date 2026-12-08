"""Motor CLAP (Contrastive Language-Audio Pretraining) sobre PyTorch ROCm (AMD Radeon 890M) / CPU."""

from __future__ import annotations

import os
import struct
import subprocess
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

from src.config import setup_logging
from src.database.db import SFXDatabase

logger = setup_logging("sfx_catalog.audio.clap")

DEFAULT_CLAP_MODEL = "laion/clap-htsat-unfused"
CLAP_SAMPLE_RATE = 48000

# Vocabulario curado de diseño sonoro para Zero-Shot Audio Tagging con CLAP
SFX_CANDIDATE_LABELS: list[tuple[str, str]] = [
    ("cinematic-riser-buildup", "a cinematic riser sound effect building up tension and pitch"),
    ("deep-sub-impact-hit", "a deep sub bass cinematic impact boom and heavy hit"),
    ("epic-braaam-horn", "an epic low brass braaam cinematic trailer horn"),
    ("fast-whoosh-whip", "a fast whoosh whip air swish transition sound"),
    ("dark-eerie-drone", "a dark eerie horror atmospheric drone pad texture"),
    ("airy-ethereal-drone", "an airy ethereal ambient tonal pad drone"),
    ("rhythmic-pulsing-drone", "a rhythmic pulsing synth drone loop"),
    ("spaceship-thruster-scifi", "a futuristic sci-fi spaceship engine hum and flyby"),
    ("scifi-laser-weapon", "a futuristic sci-fi laser energy weapon blaster shot"),
    ("ui-digital-glitch", "a futuristic digital glitch computer interface data beep"),
    ("robot-servo-mechanics", "a mechanical robot servo motor actuator and gear movement"),
    ("vehicle-car-engine", "a vehicle car motor engine revving and passing by"),
    ("footsteps-walking-foley", "footsteps walking running or body fall on ground foley"),
    ("cloth-gear-rustle", "cloth fabric leather or equipment rustling movement foley"),
    ("camera-shutter-flash", "a mechanical camera shutter click and flash"),
    ("magic-spell-elemental", "a fantasy magic spell cast chime and elemental energy"),
    ("sword-blade-combat", "a metallic sword blade slash clank medieval weapon"),
    ("gore-flesh-stab", "a visceral flesh stab blood squish and bone break"),
    ("monster-creature-roar", "a monster creature beast roar growl vocalization"),
    ("human-horror-vocal", "a human scream whisper gasp or breathing sound"),
    ("heavy-explosion-blast", "a massive explosion blast detonation and debris"),
    ("fire-flame-crackle", "fire flames burning crackling and torch whoosh"),
    ("water-splash-liquid", "water splashing bubbles pouring liquid or rain"),
    ("stone-rock-shatter", "heavy stone rock grinding impact and shattering debris"),
    ("wind-gust-howling", "wind blowing howling gust and air turbulence"),
    ("urban-city-ambience", "urban cityscape traffic crowd and street ambience"),
    ("nature-forest-ambience", "nature forest birds wind and outdoor rural ambience"),
    ("kitchen-cooking-foley", "kitchen cooking frying pan dishes and tableware foley"),
    ("gym-weights-workout", "gym fitness weights clanking and exercise machine"),
    ("door-creak-slam", "a wooden or metal door creaking opening and slamming"),
    ("musical-strings-choir", "cinematic orchestral strings choir or musical swell"),
    ("metallic-resonant-texture", "a metallic resonant ringing scrape and friction"),
    ("granular-processed-synth", "a granular processed synthesized experimental sound design"),
    ("distorted-industrial-noise", "heavily distorted aggressive industrial static noise"),
]


def _decode_ffmpeg_48k_mono(file_path: Path, max_duration_secs: float = 10.0) -> np.ndarray:
    """Decodifica cualquier formato de audio (MP3, FLAC, AIFF, WAV no estándar) a float32 48 kHz mono vía ffmpeg."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(file_path),
                "-t",
                str(max_duration_secs),
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                str(CLAP_SAMPLE_RATE),
                "-",
            ],
            capture_output=True,
            timeout=15,
            check=False,
        )
        if proc.stdout:
            arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
            if arr.size > 0:
                return np.clip(arr, -1.0, 1.0)
    except Exception as exc:
        logger.warning("Fallo decodificación ffmpeg para %s: %s", file_path, exc)
    return np.zeros(CLAP_SAMPLE_RATE, dtype=np.float32)


def load_wav_48k_mono(file_path: Path, max_duration_secs: float = 10.0) -> np.ndarray:
    """Lee un archivo de audio (WAV nativo o MP3/FLAC/AIFF vía ffmpeg) y devuelve un array float32 mono a 48 kHz."""
    if file_path.suffix.lower() != ".wav":
        return _decode_ffmpeg_48k_mono(file_path, max_duration_secs=max_duration_secs)

    with file_path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] not in (b"RIFF", b"RF64") or header[8:12] != b"WAVE":
            return _decode_ffmpeg_48k_mono(file_path, max_duration_secs=max_duration_secs)

        audio_format = 1
        channels = 1
        sample_rate = 48000
        bits_per_sample = 16
        raw_pcm = b""

        while True:
            ch = f.read(8)
            if len(ch) < 8:
                break
            cid, csz = ch[:4], struct.unpack("<I", ch[4:8])[0]
            if cid == b"fmt ":
                fmt = f.read(csz)
                if len(fmt) >= 16:
                    audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack(
                        "<HHIIHH", fmt[:16]
                    )
                    if audio_format == 65534 and len(fmt) >= 26:
                        audio_format = struct.unpack("<H", fmt[24:26])[0]
                if csz % 2 == 1:
                    f.seek(1, 1)
            elif cid == b"data":
                bytes_per_sample = max(1, bits_per_sample // 8)
                frame_size = max(1, channels * bytes_per_sample)
                max_bytes = int(sample_rate * max_duration_secs) * frame_size
                raw_pcm = f.read(min(csz, max_bytes))
                break
            else:
                f.seek(csz + (csz % 2), 1)

    if not raw_pcm or channels < 1:
        return np.zeros(CLAP_SAMPLE_RATE, dtype=np.float32)

    bytes_per_sample = bits_per_sample // 8
    frame_size = bytes_per_sample * channels
    usable_len = (len(raw_pcm) // frame_size) * frame_size
    raw_pcm = raw_pcm[:usable_len]

    if bits_per_sample == 16 and audio_format == 1:
        arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    elif bits_per_sample == 24 and audio_format == 1:
        raw_u8 = np.frombuffer(raw_pcm, dtype=np.uint8).reshape(-1, 3)
        b0 = raw_u8[:, 0].astype(np.int32)
        b1 = raw_u8[:, 1].astype(np.int32) << 8
        b2 = raw_u8[:, 2].astype(np.int32) << 16
        ival = b0 | b1 | b2
        ival = np.where(ival & 0x800000, ival - 0x1000000, ival)
        arr = ival.astype(np.float32) / 8388608.0
    elif bits_per_sample == 32 and audio_format == 3:
        arr = np.frombuffer(raw_pcm, dtype=np.float32).copy()
    elif bits_per_sample == 32 and audio_format == 1:
        arr = np.frombuffer(raw_pcm, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return np.zeros(CLAP_SAMPLE_RATE, dtype=np.float32)

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)

    if arr.size == 0:
        return np.zeros(CLAP_SAMPLE_RATE, dtype=np.float32)

    # Remuestreo lineal rápido en NumPy si la frecuencia difiere de 48 kHz
    if sample_rate != CLAP_SAMPLE_RATE and sample_rate > 0:
        target_len = max(1, int(round(len(arr) * (CLAP_SAMPLE_RATE / sample_rate))))
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    return np.clip(arr, -1.0, 1.0)


def embedding_to_bytes(vec: np.ndarray) -> bytes:
    """Serializa un vector float32 normalizado a bytes para SQLite BLOB."""
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.astype(np.float32).tobytes()


def bytes_to_embedding(blob: bytes) -> np.ndarray:
    """Deserializa un BLOB de SQLite de vuelta a vector numpy float32."""
    return np.frombuffer(blob, dtype=np.float32)


class CLAPEngine:
    """Motor híbrido de embeddings acústico-semánticos y Zero-Shot Audio Tagging con CLAP."""

    def __init__(self, model_name: str = DEFAULT_CLAP_MODEL, device: str | None = None) -> None:
        self.model_name = model_name
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" and torch.cuda.is_available() else "CPU"
        logger.info("Inicializando CLAP (%s) en dispositivo: %s (%s)", model_name, self.device, gpu_name)

        self.processor = ClapProcessor.from_pretrained(model_name)
        self.model = ClapModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        self._label_tags = [tag for tag, _ in SFX_CANDIDATE_LABELS]
        self._label_prompts = [prompt for _, prompt in SFX_CANDIDATE_LABELS]
        self._label_embeddings: np.ndarray | None = None

    def _get_label_embeddings(self) -> np.ndarray:
        """Calcula y cachea en memoria los embeddings de texto del vocabulario de diseño sonoro."""
        if self._label_embeddings is None:
            self._label_embeddings = self.encode_texts(self._label_prompts)
        return self._label_embeddings

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Genera embeddings L2-normalizados (N, 512) para una lista de consultas de texto."""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        text_Step = self.model.get_text_features(**inputs)
        if hasattr(text_Step, "pooler_output"):
            embeds = text_Step.pooler_output
        elif isinstance(text_Step, torch.Tensor):
            embeds = text_Step
        else:
            embeds = text_Step[0]
        embeds = torch.nn.functional.normalize(embeds, dim=-1)
        return embeds.cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_audios_and_tag(
        self,
        wav_paths: list[Path],
        top_k_tags: int = 3,
    ) -> list[tuple[np.ndarray, list[str]]]:
        """
        Extrae en lote el embedding (512-d) y las etiquetas Zero-Shot de cada archivo WAV.
        Devuelve una lista de tuplas (embedding_np, lista_de_tags_clap).
        """
        waveforms = [load_wav_48k_mono(p) for p in wav_paths]
        inputs = self.processor(
            audio=waveforms,
            sampling_rate=CLAP_SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        audio_out = self.model.get_audio_features(**inputs)
        if hasattr(audio_out, "pooler_output"):
            embeds = audio_out.pooler_output
        elif isinstance(audio_out, torch.Tensor):
            embeds = audio_out
        else:
            embeds = audio_out[0]
        embeds = torch.nn.functional.normalize(embeds, dim=-1)
        audio_vecs = embeds.cpu().numpy().astype(np.float32)

        label_vecs = self._get_label_embeddings()
        sims = audio_vecs @ label_vecs.T  # (batch, num_labels)

        results: list[tuple[np.ndarray, list[str]]] = []
        for i in range(len(wav_paths)):
            top_indices = np.argsort(sims[i])[::-1][:top_k_tags]
            tags = [self._label_tags[idx] for idx in top_indices]
            results.append((audio_vecs[i], tags))

        return results

    @torch.inference_mode()
    def encode_single_audio_detailed(
        self,
        audio_path: Path,
        top_k_tags: int = 5,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """
        Analiza un archivo de audio individual devolviendo su embedding (512-d)
        y las etiquetas Zero-Shot con su descripción y score de similitud acústica.
        """
        waveform = load_wav_48k_mono(audio_path)
        inputs = self.processor(
            audio=[waveform],
            sampling_rate=CLAP_SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        audio_out = self.model.get_audio_features(**inputs)
        if hasattr(audio_out, "pooler_output"):
            embeds = audio_out.pooler_output
        elif isinstance(audio_out, torch.Tensor):
            embeds = audio_out
        else:
            embeds = audio_out[0]
        embeds = torch.nn.functional.normalize(embeds, dim=-1)
        audio_vec = embeds.cpu().numpy().astype(np.float32)[0]

        label_vecs = self._get_label_embeddings()
        sims = audio_vec @ label_vecs.T

        top_indices = np.argsort(sims)[::-1][:top_k_tags]
        detailed_tags: list[dict[str, Any]] = []
        for idx in top_indices:
            detailed_tags.append(
                {
                    "tag": self._label_tags[int(idx)],
                    "prompt": self._label_prompts[int(idx)],
                    "score": round(float(sims[int(idx)]), 4),
                }
            )
        return audio_vec, detailed_tags


def search_by_audio_file_similarity(
    db: SFXDatabase,
    engine: CLAPEngine,
    audio_path: Path | str,
    category: str | None = None,
    max_duration: float | None = None,
    min_duration: float | None = None,
    limit: int = 10,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Búsqueda Audio-a-Audio: compara un archivo de audio contra todos los embeddings del catálogo.
    Devuelve (audio_vec, detailed_zero_shot_tags, similar_catalog_items).
    """
    target_path = Path(audio_path).resolve()
    audio_vec, detailed_tags = engine.encode_single_audio_detailed(target_path, top_k_tags=5)

    candidates = db.fetch_all_embeddings(
        model_name=engine.model_name,
        category=category,
        max_duration=max_duration,
        min_duration=min_duration,
    )
    if not candidates:
        return audio_vec, detailed_tags, []

    matrix = np.vstack([bytes_to_embedding(row["embedding"]) for row in candidates])
    scores = matrix @ audio_vec

    top_idx = np.argsort(scores)[::-1][:limit]
    similar_items: list[dict[str, Any]] = []
    for idx in top_idx:
        item = dict(candidates[int(idx)])
        item.pop("embedding", None)
        item["similarity"] = round(float(scores[int(idx)]), 4)
        similar_items.append(item)

    return audio_vec, detailed_tags, similar_items


def search_by_clap_similarity(
    db: SFXDatabase,
    engine: CLAPEngine,
    query_text: str,
    category: str | None = None,
    max_duration: float | None = None,
    min_duration: float | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Busca sonidos comparando el embedding de texto de la consulta contra los embeddings de audio en SQLite."""
    candidates = db.fetch_all_embeddings(
        model_name=engine.model_name,
        category=category,
        max_duration=max_duration,
        min_duration=min_duration,
    )
    if not candidates:
        return []

    query_vec = engine.encode_texts([query_text])[0]
    matrix = np.vstack([bytes_to_embedding(row["embedding"]) for row in candidates])
    scores = matrix @ query_vec

    top_idx = np.argsort(scores)[::-1][:limit]
    results: list[dict[str, Any]] = []
    for idx in top_idx:
        item = dict(candidates[int(idx)])
        item.pop("embedding", None)
        item["similarity"] = round(float(scores[int(idx)]), 4)
        results.append(item)

    return results

