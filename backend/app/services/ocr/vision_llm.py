"""Optional vision-LLM OCR engine for full handwritten prescriptions.

The engine implements the normal ``BaseOCREngine`` contract, so its output feeds
the existing regex/extraction, fuzzy matching, confidence and verification
stages unchanged. It is disabled by default because hosted providers receive
the prescription image, which may contain PHI.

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
import os
from typing import Any

import cv2
import numpy as np

from app.config import settings

from .base import BaseOCREngine

DEFAULT_PROMPT = """Transcribe this handwritten prescription image exactly.
Return plain text only, preserving line order. Include medicine names, strengths,
forms, frequencies and durations when visible. Do not diagnose, prescribe or add
medical advice. Write [unclear] for any token you cannot read; never guess."""


class VisionLLMEngine(BaseOCREngine):
    name = "vision_llm"
    display_name = "Vision LLM"
    preferred_preprocess = "enhanced"

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.preferred_preprocess = str(options.get("preferred_preprocess", "enhanced"))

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

    def _encode_image(self, image: np.ndarray) -> str:
        if image is None or getattr(image, "size", 0) == 0:
            raise ValueError("Cannot send an empty prescription image")
        success, buffer = cv2.imencode(".png", image)
        if not success:
            raise ValueError("Unable to encode the prescription image as PNG")
        return base64.b64encode(buffer.tobytes()).decode("ascii")

    def _extract(self, image: np.ndarray) -> str:
        encoded = self._encode_image(image)
        prompt = str(self.options.get("prompt") or DEFAULT_PROMPT).strip()
        if self.provider == "openai_compatible":
            return self._extract_openai(encoded, prompt)
        if self.provider == "ollama":
            return self._extract_ollama(encoded, prompt)
        raise ValueError(f"Unsupported vision LLM provider: {self.provider}")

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
