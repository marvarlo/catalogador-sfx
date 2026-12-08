"""Cliente HTTP para clasificación de SFX mediante Gemma en Lemonade Server (localhost:13305)."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from src.config import DEFAULT_LLM_MODEL, LLM_BASE_URL, setup_logging

logger = setup_logging("sfx_catalog.llm.gemma")

SYSTEM_PROMPT = """You are an expert cinematic Sound Effects (SFX) librarian and sound designer.
Your task is to classify sound effects into standardized Category and SubCategory pairs.

CRITICAL CLASSIFICATION HIERARCHY (Must follow strictly in this priority order):
1. Sound Function (e.g. Riser, Impact, Whoosh, Drone, Transition, Braaam, Ambience, Foley, UI)
2. Sound Design style (e.g. Cinematic, Sci-Fi, Horror, Fantasy, Organic, Mechanical)
3. Processing applied (e.g. Granular, Distorted, Processed, Reversed, Tonal)
4. Original source (e.g. Vehicle, Fire, Water, Metal, Footsteps, Vocal)

Example Rule:
If a sound is named "Steampunk Motor Launch Riser" or is in a Vehicle context with a Riser function:
- Category: "SFX - Transitions & Risers" or "SFX - Vehicle / Automotive"
- SubCategory: "Processed & Cinematic Transitions" (because its primary sonic function is a cinematic riser/transition, NOT a literal motor recording).

Return ONLY valid JSON without markdown code fences or extra explanation."""


class GemmaClient:
    """Cliente sin dependencias externas para el servidor local Lemonade OpenAI-compatible."""

    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = DEFAULT_LLM_MODEL,
        timeout_secs: int = 90,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_secs = timeout_secs

    def is_available(self) -> bool:
        """Verifica si el servidor Lemonade responde en localhost:13305."""
        url = f"{self.base_url}/models"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError) as exc:
            logger.warning("Servidor LLM no disponible en %s: %s", url, exc)
            return False

    def classify_item(
        self,
        filename: str,
        description: str,
        audio_tags: str = "",
        acoustic_summary: str = "",
        catid: str = "",
        library: str = "",
    ) -> dict[str, str]:
        """Clasifica un único sonido consumiendo únicamente metadatos textuales y acústicos."""
        user_prompt = (
            "Classify the following sound effect into JSON with keys "
            '"Category", "SubCategory", and "Tags" (comma-separated semantic tags):\n\n'
            f"- Filename: {filename}\n"
            f"- UCS CatID: {catid}\n"
            f"- Library Context: {library}\n"
            f"- Description: {description}\n"
            f"- Audio Tags: {audio_tags or 'N/A'}\n"
            f"- Acoustic Analysis: {acoustic_summary or 'N/A'}\n"
        )

        raw = self._chat_completion(user_prompt)
        parsed = self._extract_json_object(raw)
        return {
            "Category": str(parsed.get("Category", "")).strip(),
            "SubCategory": str(parsed.get("SubCategory", "")).strip(),
            "Tags": str(parsed.get("Tags", "")).strip(),
        }

    def describe_audio_from_analysis(
        self,
        filename: str,
        acoustic_summary: str,
        clap_tags: list[dict[str, Any]],
        similar_sfx: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Genera posibles descripciones detalladas (ES/EN), Categoría, SubCategoría y nombre UCS sugerido
        usando las etiquetas acústicas de CLAP y los vecinos más cercanos del catálogo.
        """
        neighbors_str = "\n".join(
            f"  {i}. [sim={n.get('similarity', 0):.3f}] {n.get('category')} > {n.get('subcategory')} | "
            f"Desc: {n.get('description')} (File: {n.get('filename')})"
            for i, n in enumerate(similar_sfx[:5], start=1)
        )
        tags_str = ", ".join(f"{t['tag']} ({t['score']:.2f})" for t in clap_tags)

        user_prompt = (
            "Analyze the following sound effect based on its filename, acoustic DSP metrics, "
            "CLAP zero-shot audio tags, and its 5 closest acoustic neighbors in our SFX library.\n\n"
            f"- Input Filename: {filename}\n"
            f"- Acoustic Metrics: {acoustic_summary}\n"
            f"- CLAP Zero-Shot Audio Tags: {tags_str}\n"
            f"- Closest Acoustic Matches in Library:\n{neighbors_str}\n\n"
            "Return ONLY a JSON object with these exact keys:\n"
            '- "Category": Standardized Category (e.g. "SFX - Sci-Fi & Futuristic")\n'
            '- "SubCategory": Standardized SubCategory prioritizing sonic function\n'
            '- "Descriptions_ES": Array of 3 possible detailed descriptions in Spanish explaining what this sound resembles and how to use it\n'
            '- "Descriptions_EN": Array of 3 possible professional SFX library descriptions in English\n'
            '- "Suggested_UCS_Filename": A standardized UCS filename (e.g. "SCIEnrg_Description_Vendor_Library.wav")\n'
        )
        raw = self._chat_completion(user_prompt)
        return self._extract_json_object(raw)

    def classify_batch(self, items: list[dict[str, Any]]) -> dict[int, dict[str, str]]:
        """Clasifica un lote de sonidos en una sola llamada a Gemma devolviendo un mapa por id."""
        if not items:
            return {}

        lines = [
            "Classify each of the following sound effects following the strict priority hierarchy "
            "(1. Sound Function, 2. Sound Design, 3. Processing, 4. Original Source).",
            'Return ONLY a JSON array of objects, each with keys: "id", "Category", "SubCategory", "Tags".\n',
        ]
        for item in items:
            acoustic = (
                f"duration={item.get('duration_secs', 0)}s, "
                f"rms={item.get('rms_energy')}, "
                f"centroid={item.get('spectral_centroid')}Hz, "
                f"transients/s={item.get('transients_per_sec')}"
            )
            lines.append(
                f"ID: {item['id']} | Filename: {item.get('filename', '')} | "
                f"CatID: {item.get('catid', '')} | Library: {item.get('library', '')} | "
                f"Description: {item.get('description', '')} | "
                f"Audio Tags: {item.get('audio_tags', '')} | Acoustic: {acoustic}"
            )

        raw = self._chat_completion("\n".join(lines))
        parsed_list = self._extract_json_array(raw)
        results: dict[int, dict[str, str]] = {}

        for entry in parsed_list:
            if not isinstance(entry, dict) or "id" not in entry:
                continue
            try:
                sfx_id = int(entry["id"])
            except (ValueError, TypeError):
                continue
            cat = str(entry.get("Category", "")).strip()
            subcat = str(entry.get("SubCategory", "")).strip()
            raw_tags = entry.get("Tags", "")
            if isinstance(raw_tags, list):
                tags = ", ".join(str(t).strip() for t in raw_tags if str(t).strip())
            else:
                tags = str(raw_tags).strip()
            if cat and subcat:
                results[sfx_id] = {
                    "Category": cat,
                    "SubCategory": subcat,
                    "Tags": tags,
                }
        return results

    def _chat_completion(self, user_prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 2048,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_secs) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices", [])
            if not choices:
                return ""
            return str(choices[0].get("message", {}).get("content", ""))

    @staticmethod
    def _extract_json_object(text: str) -> dict[str, Any]:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return {}
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _extract_json_array(text: str) -> list[dict[str, Any]]:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if not match:
            obj = GemmaClient._extract_json_object(cleaned)
            return [obj] if obj else []
        try:
            arr = json.loads(match.group(0))
            return arr if isinstance(arr, list) else []
        except json.JSONDecodeError:
            return []

