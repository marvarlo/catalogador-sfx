"""Análisis acústico local de archivos WAV (RMS, centroide espectral, rolloff, transitorios)."""

from __future__ import annotations

import math
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.audio.metadata import parse_non_wav_duration
from src.config import setup_logging

logger = setup_logging("sfx_catalog.audio.analyzer")


@dataclass(slots=True)
class AcousticFeatures:
    """Métricas acústicas extraídas de un archivo de audio."""

    duration_secs: float
    rms_energy: float
    spectral_centroid: float
    spectral_rolloff: float
    transients_per_sec: float
    audio_tags: list[str]

    def tags_as_string(self) -> str:
        """Devuelve las etiquetas acústicas unidas por coma."""
        return ", ".join(self.audio_tags)


def _decode_wav_mono_samples(file_path: Path, max_samples: int = 48000 * 15) -> tuple[list[float], int, float]:
    """Extrae muestras mono normalizadas [-1.0, 1.0], sample_rate y duración real de WAV o MP3/FLAC."""
    if file_path.suffix.lower() != ".wav":
        duration = parse_non_wav_duration(file_path)
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(file_path),
                    "-t",
                    "15",
                    "-f",
                    "s16le",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-",
                ],
                capture_output=True,
                timeout=15,
                check=False,
            )
            raw = proc.stdout
            count = len(raw) // 2
            if count > 0:
                ints = struct.unpack(f"<{count}h", raw[: count * 2])
                return [val / 32768.0 for val in ints], 16000, duration
        except Exception as exc:
            logger.warning("Fallo ffmpeg en análisis DSP para %s: %s", file_path, exc)
        return [], 16000, duration

    with file_path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] not in (b"RIFF", b"RF64") or header[8:12] != b"WAVE":
            return [], 44100, 0.0

        audio_format = 1
        channels = 1
        sample_rate = 44100
        byte_rate = 88200
        bits_per_sample = 16
        raw_pcm = b""
        data_size = 0

        while True:
            ch = f.read(8)
            if len(ch) < 8:
                break
            cid, csz = ch[:4], struct.unpack("<I", ch[4:8])[0]
            if cid == b"fmt ":
                fmt = f.read(csz)
                if len(fmt) >= 16:
                    audio_format, channels, sample_rate, byte_rate, _, bits_per_sample = struct.unpack(
                        "<HHIIHH", fmt[:16]
                    )
                    if audio_format == 65534 and len(fmt) >= 26:
                        audio_format = struct.unpack("<H", fmt[24:26])[0]
                if csz % 2 == 1:
                    f.seek(1, 1)
            elif cid == b"data":
                data_size = csz
                bytes_per_frame = max(1, channels * (bits_per_sample // 8))
                bytes_to_read = min(csz, max_samples * bytes_per_frame)
                raw_pcm = f.read(bytes_to_read)
                break
            else:
                f.seek(csz + (csz % 2), 1)

    duration = round(data_size / byte_rate, 3) if byte_rate > 0 else 0.0
    if not raw_pcm or channels < 1:
        return [], sample_rate, duration

    bytes_per_sample = bits_per_sample // 8
    frame_size = bytes_per_sample * channels
    total_frames = len(raw_pcm) // frame_size
    if total_frames == 0:
        return [], sample_rate, duration

    # Submuestreo uniforme si el archivo tiene muchos frames para mantener análisis rápido
    step = max(1, total_frames // 32768)
    samples: list[float] = []

    for frame_idx in range(0, total_frames, step):
        offset = frame_idx * frame_size
        if bits_per_sample == 16 and audio_format == 1:
            val = struct.unpack_from("<h", raw_pcm, offset)[0] / 32768.0
        elif bits_per_sample == 24 and audio_format == 1:
            b0, b1, b2 = raw_pcm[offset : offset + 3]
            ival = b0 | (b1 << 8) | (b2 << 16)
            if ival & 0x800000:
                ival -= 0x1000000
            val = ival / 8388608.0
        elif bits_per_sample == 32 and audio_format == 3:
            val = struct.unpack_from("<f", raw_pcm, offset)[0]
        elif bits_per_sample == 32 and audio_format == 1:
            val = struct.unpack_from("<i", raw_pcm, offset)[0] / 2147483648.0
        else:
            val = 0.0

        if math.isnan(val) or math.isinf(val):
            val = 0.0
        samples.append(max(-1.0, min(1.0, val)))

    effective_sr = max(1000, sample_rate // step)
    return samples, effective_sr, duration


def analyze_wav_file(file_path: Path) -> AcousticFeatures:
    """Extrae RMS, centroide espectral, rolloff, transitorios y etiquetas semánticas acústicas."""
    samples, eff_sr, duration = _decode_wav_mono_samples(file_path)
    if not samples or len(samples) < 16:
        return AcousticFeatures(
            duration_secs=duration,
            rms_energy=0.0,
            spectral_centroid=0.0,
            spectral_rolloff=0.0,
            transients_per_sec=0.0,
            audio_tags=["silent-or-unreadable"],
        )

    n = len(samples)
    rms = math.sqrt(sum(s * s for s in samples) / n)

    # Estimación espectral y de transitorios por ventanas cortas
    window_size = min(256, max(32, n // 32))
    num_windows = max(1, n // window_size)

    window_energies: list[float] = []
    zero_crossings_total = 0

    for i in range(num_windows):
        chunk = samples[i * window_size : (i + 1) * window_size]
        e = math.sqrt(sum(c * c for c in chunk) / len(chunk))
        window_energies.append(e)
        for j in range(1, len(chunk)):
            if (chunk[j - 1] >= 0.0 > chunk[j]) or (chunk[j - 1] < 0.0 <= chunk[j]):
                zero_crossings_total += 1

    zcr = zero_crossings_total / max(1, num_windows * window_size)
    spectral_centroid = round(zcr * (eff_sr / 2.0), 1)
    spectral_rolloff = round(min(eff_sr / 2.0, spectral_centroid * 1.85), 1)

    mean_e = sum(window_energies) / len(window_energies)
    threshold = max(0.02, mean_e * 1.8)
    transients = 0
    for i in range(1, len(window_energies)):
        if window_energies[i] > threshold and window_energies[i] > window_energies[i - 1] * 1.4:
            transients += 1

    transients_per_sec = round(transients / max(0.1, duration), 2)

    # Generación de etiquetas acústicas objetivas para enriquecer el prompt de Gemma
    tags: list[str] = []
    if duration < 1.0:
        tags.append("one-shot-short")
    elif duration < 4.0:
        tags.append("short-sfx")
    elif duration < 12.0:
        tags.append("medium-duration")
    else:
        tags.append("long-sustained")

    if rms >= 0.22:
        tags.append("high-energy-loud")
    elif rms >= 0.07:
        tags.append("moderate-energy")
    else:
        tags.append("low-energy-subtle")

    if spectral_centroid >= 2200:
        tags.append("bright-high-freq")
    elif spectral_centroid >= 700:
        tags.append("mid-frequency-balanced")
    else:
        tags.append("dark-low-sub")

    if transients_per_sec >= 2.0:
        tags.append("percussive-transient")
    elif transients_per_sec <= 0.3 and duration >= 4.0:
        tags.append("smooth-texture-or-drone")

    # Detectar perfil envolvente (Riser vs Impact/Decay)
    if len(window_energies) >= 4:
        first_half = sum(window_energies[: len(window_energies) // 2])
        second_half = sum(window_energies[len(window_energies) // 2 :])
        if second_half > first_half * 1.45:
            tags.append("rising-envelope")
        elif first_half > second_half * 1.6:
            tags.append("decaying-impact-envelope")

    return AcousticFeatures(
        duration_secs=duration,
        rms_energy=round(rms, 4),
        spectral_centroid=spectral_centroid,
        spectral_rolloff=spectral_rolloff,
        transients_per_sec=transients_per_sec,
        audio_tags=tags,
    )

