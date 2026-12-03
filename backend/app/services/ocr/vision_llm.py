"""Optional vision-LLM OCR engine for full handwritten prescriptions.

The engine implements the normal ``BaseOCREngine`` contract, so its structured
output feeds the existing regex/extraction, fuzzy matching, confidence and
verification stages unchanged. It is disabled by default because hosted
providers receive the prescription image, which may contain PHI.

Supported providers:

* ``openai_compatible`` - OpenAI, OpenRouter, vLLM, LM Studio, etc. via
  ``/chat/completions`` with an image data URL.
* ``ollama`` - a local Ollama server via ``/api/generate`` with base64 images.

API keys are read from an environment variable named by ``api_key_env`` and are
never written to configuration or logs.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import re
from typing import Any

import cv2
import numpy as np

from app.config import settings
from app.services.logging import get_logger
from app.services.preprocess import ORIGINAL_MAX_DIMENSION

from .base import BaseOCREngine

DEFAULT_PROMPT = """Read this handwritten prescription image and identify only the
medicines that are actually written on it. Return JSON only, with no markdown
fences and no commentary, in exactly this shape:
{"medicines":[{"text":"<medicine name exactly as written>","strength":"<strength or null>","form":"<form or null>","frequency":"<frequency or null>","legible":true}]}

Rules:
- One object per medicine line.
- Keep "text" verbatim as written. Do not guess or substitute a similar brand.
- Use null for any field that is not visible.
- Set "legible" to false when the medicine name cannot be read reliably.
- Do not output placeholder tokens such as [unclear]; omit unreadable fields or
  medicines instead.
- Do not diagnose, prescribe or add medical advice."""

MAX_PROVIDER_IMAGE_DIMENSION = ORIGINAL_MAX_DIMENSION
_FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_UNCLEAR_TOKEN = re.compile(
    r"(?:[\[\(\<]\s*(?:(?:unclear|illegible|unreadable|unknown|not\s+clear|not\s+legible)\b[^\]\)\>]*|\?+|\.{2,})[\]\)\>]"
    r"|\b(?:unclear|illegible|unreadable)\b)",
    re.IGNORECASE,
)
_LOGGER = get_logger("ocr.vision_llm")


def _clean_value(value: Any) -> str:
    """Return a compact string with uncertainty placeholders removed."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = _UNCLEAR_TOKEN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(" \t\r\n,;:-")
    return text


def _is_legible(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() not in {
        "false",
        "0",
        "no",
        "n",
        "unclear",
        "illegible",
        "unreadable",
    }


def _decode_json_payload(raw: str) -> Any:
    """Decode JSON even when a model wraps it in prose or a code fence."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Vision LLM response was empty")
    text = raw.strip().lstrip("\ufeff")
    candidates: list[str] = []
    fenced = _FENCED_JSON.search(text)
    if fenced:
        candidates.append(fenced.group(1))
    candidates.append(text)

    decoder = json.JSONDecoder()
    for candidate in candidates:
        stripped = candidate.strip()
        if not stripped:
            continue
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
        for index, character in enumerate(stripped):
            if character not in "[{":
                continue
            try:
                payload, _ = decoder.raw_decode(stripped[index:])
            except json.JSONDecodeError:
                continue
            return payload
    raise ValueError("Vision LLM response was not valid JSON")


def _entries_from_payload(payload: Any) -> list[Any]:
    if isinstance(payload, dict):
        entries = payload.get("medicines")
        if entries is None and "text" in payload:
            return [payload]
        if isinstance(entries, list):
            return entries
        if isinstance(entries, dict):
            return [entries]
        raise ValueError("Vision LLM JSON is missing a 'medicines' list")
    if isinstance(payload, list):
        return payload
    raise ValueError("Vision LLM JSON must be an object or a list")


def parse_vision_response(raw: str) -> str:
    """Convert a structured vision-LLM response into plain prescription lines.

    Illegible entries and uncertainty placeholders are dropped before this
    text can reach the regex extractor and medicine matcher. The returned text
    includes the structured strength, form and frequency fields when present so
    the existing entity extractor can use them.
    """
    entries = _entries_from_payload(_decode_json_payload(raw))
    lines: list[str] = []
    dropped_illegible = 0
    dropped_empty = 0

    for entry in entries:
        if not isinstance(entry, dict):
            dropped_empty += 1
            continue
        if not _is_legible(entry.get("legible", True)):
            dropped_illegible += 1
            continue

        text = _clean_value(entry.get("text"))
        if not text:
            dropped_empty += 1
            continue

        parts = [text]
        for field in ("strength", "form", "frequency"):
            value = _clean_value(entry.get(field))
            if value and value.casefold() not in text.casefold():
                parts.append(value)
        line = _clean_value(" ".join(parts))
        if line:
            lines.append(line)
        else:
            dropped_empty += 1

    _LOGGER.info(
        "vision_llm_structured_output",
        extra={
            "output_summary": (
                f"entries={len(entries)} kept={len(lines)} "
                f"dropped_illegible={dropped_illegible} "
                f"dropped_empty={dropped_empty}"
            )
        },
    )
    return "\n".join(lines)


class VisionLLMEngine(BaseOCREngine):
    name = "vision_llm"
    display_name = "Vision LLM"
    preferred_preprocess = "original"

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.preferred_preprocess = str(
            options.get("preferred_preprocess", "original")
        )

    @property
    def provider(self) -> str:
        return str(
            os.getenv("VISION_LLM_PROVIDER")
            or self.options.get("provider", "openai_compatible")
        ).lower()

    @property
    def model(self) -> str:
        return str(os.getenv("VISION_LLM_MODEL") or self.options.get("model", "")).strip()

    @property
    def api_base(self) -> str:
        return str(
            os.getenv("VISION_LLM_API_BASE") or self.options.get("api_base", "")
        ).strip()

    @property
    def api_key_env(self) -> str:
        return str(self.options.get("api_key_env", "VISION_LLM_API_KEY"))

    def _api_key(self) -> str:
        return os.getenv(self.api_key_env, "").strip()

    def available(self) -> bool:
        if not bool(self.options.get("enabled", False)):
            return False
        if importlib.util.find_spec("httpx") is None:
            return False
        if not self.model:
            return False
        if not self.api_base:
            return False
        if self.provider == "openai_compatible":
            return bool(self._api_key())
        if self.provider == "ollama":
            return True
        return False

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        """Keep the original colour pixels, resizing only above the provider cap."""
        if image is None or getattr(image, "size", 0) == 0:
            raise ValueError("Cannot send an empty prescription image")
        if image.ndim == 2:
            prepared = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            prepared = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim == 3 and image.shape[2] == 3:
            prepared = np.ascontiguousarray(image)
        else:
            raise ValueError(f"Unsupported prescription image shape: {image.shape}")

        max_dimension = int(
            self.options.get("max_image_dimension", MAX_PROVIDER_IMAGE_DIMENSION)
        )
        height, width = prepared.shape[:2]
        longest = max(height, width)
        if longest <= max_dimension:
            return prepared
        scale = max_dimension / float(longest)
        return cv2.resize(
            prepared,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    def _encode_image(self, image: np.ndarray) -> str:
        prepared = self._prepare_image(image)
        success, buffer = cv2.imencode(".png", prepared)
        if not success:
            raise ValueError("Unable to encode the prescription image as PNG")
        return base64.b64encode(buffer.tobytes()).decode("ascii")

    def _extract(self, image: np.ndarray) -> str:
        encoded = self._encode_image(image)
        prompt = str(self.options.get("prompt") or DEFAULT_PROMPT).strip()
        if self.provider == "openai_compatible":
            raw = self._extract_openai(encoded, prompt)
        elif self.provider == "ollama":
            raw = self._extract_ollama(encoded, prompt)
        else:
            raise ValueError(f"Unsupported vision LLM provider: {self.provider}")
        return parse_vision_response(raw)

    def _extract_openai(self, encoded: str, prompt: str) -> str:
        import httpx

        base = self.api_base.rstrip("/")
        payload = {
            "model": self.model,
            "temperature": float(self.options.get("temperature", 0)),
            "max_tokens": int(self.options.get("max_tokens", 1024)),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{encoded}"},
                        },
                    ],
                }
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key()}",
            "Content-Type": "application/json",
        }
        timeout = float(self.options.get("timeout_seconds", 60))
        with httpx.Client(timeout=timeout) as client:
            response = client.post(f"{base}/chat/completions", json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("Vision LLM response did not contain message content") from error
        return _content_to_text(content)

    def _extract_ollama(self, encoded: str, prompt: str) -> str:
        import httpx

        base = (self.api_base or "http://localhost:11434").rstrip("/")
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [encoded],
            "stream": False,
            "options": {
                "temperature": float(self.options.get("temperature", 0)),
                "num_predict": int(self.options.get("max_tokens", 1024)),
            },
        }
        timeout = float(self.options.get("timeout_seconds", 120))
        with httpx.Client(timeout=timeout) as client:
            response = client.post(f"{base}/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()
        text = data.get("response") if isinstance(data, dict) else None
        if not isinstance(text, str):
            raise ValueError("Ollama response did not contain text")
        return text


def _content_to_text(content: Any) -> str:
    """Normalise OpenAI-style content that may be a string or content parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content or "")


def get_vision_llm_status() -> dict[str, Any]:
    """Public, secret-free status for the model-info endpoint."""
    config = dict(settings.ocr_engines.get("vision_llm") or {})
    engine = VisionLLMEngine(**config)
    provider = engine.provider
    api_key_configured = bool(engine._api_key()) if provider == "openai_compatible" else None
    if provider == "openai_compatible" and not api_key_configured:
        note = (
            f"Disabled or missing {engine.api_key_env}. Hosted providers receive the "
            "prescription image; do not enable with PHI without a data agreement."
        )
    elif provider == "ollama":
        note = "Local Ollama vision model; images stay on the configured server."
    else:
        note = "Vision LLM OCR is optional and off by default."
    return {
        "name": "vision-llm-ocr",
        "version": "1.0.0",
        "enabled": bool(config.get("enabled", False)),
        "available": engine.available(),
        "method": f"{provider}:{engine.model or 'not configured'}",
        "metrics": {},
        "note": note,
    }
