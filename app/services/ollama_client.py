import os
import logging
import re
import time
from typing import Any, Optional

import httpx

from app.core.config import settings
from app.schemas.assistant import OllamaGenerationResult


logger = logging.getLogger("app.ai")


class OllamaClientError(Exception):
    """Base exception for safe translation at the API boundary."""


class OllamaUnavailableError(OllamaClientError):
    pass


class OllamaTimeoutError(OllamaClientError):
    pass


class OllamaInvalidResponseError(OllamaClientError):
    pass


class OllamaClient:
    def __init__(self):
        self.url = "https://openrouter.ai/api/v1/chat/completions"
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        # Qwen3-VL (and Claude Haiku, tested as an alternative) confuse Khmer
        # script for visually-similar Lao script on real receipt photos.
        # Gemini reads Khmer correctly in the same test, so it's the vision
        # model for OCR despite Qwen being cheaper.
        self.vision_model = "google/gemini-2.5-flash"
        self.text_model = "qwen/qwen-2.5-7b-instruct"
        self.ollama_base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.ollama_model = settings.OLLAMA_MODEL
        # qwen2.5vl:3b is ~2x faster but tested with reproducible accuracy
        # errors (wrong currency code, wrong item price) on real receipts --
        # not worth the speedup for a task where correctness matters. Only
        # used for local dev (production uses the OpenRouter vision_model).
        self.local_vision_model = "qwen2.5vl:7b"
        self.ai_timeout = settings.AI_REQUEST_TIMEOUT_SECONDS

    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        images: Optional[list[str]] = None,
        model: Optional[str] = None,
        temperature: float = 0,
        top_p: float = 0.1,
        max_tokens: int = 700,
        response_format: Optional[dict] = None,  # Support OpenRouter JSON Schema
        provider_sort: Optional[str] = "throughput",
        **kwargs,  # Gracefully swallow unused kwargs
    ) -> str:
        if not self.api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is not set."
            )
        messages = []

        # 1. Add system prompt if provided
        if system:
            messages.append({"role": "system", "content": system})

        # 2. Add user prompt with/without images
        if images:
            content = [{"type": "text", "text": prompt}]
            for img_b64 in images:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
                })
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model or self.text_model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }

        # Handle Structured Outputs for OpenRouter
        if response_format:
            payload["response_format"] = response_format

        if provider_sort:
            payload["provider"] = {"sort": provider_sort}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(self.url, json=payload, headers=headers)
            elapsed = time.perf_counter() - t0

            if response.status_code != 200:
                print("OPENROUTER ERROR RESPONSE:", response.text)
            response.raise_for_status()
            data = response.json()

            choice = data["choices"][0]
            content = choice["message"]["content"]

            provider_used = data.get("provider", "unknown")
            print(
                f"[OpenRouter] model={payload['model']} provider={provider_used} "
                f"elapsed={elapsed:.2f}s"
            )

            if choice.get("finish_reason") == "length":
                print(
                    f"WARNING: OpenRouter response was truncated (finish_reason=length). "
                    f"Consider raising max_tokens (currently {max_tokens})."
                )

            return content

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        generation_config: dict[str, Any] | None = None,
        output_schema: dict[str, Any] | None = None,
        images: Optional[list[str]] = None,
        timeout: Optional[float] = None,
    ) -> OllamaGenerationResult:
        """Generate structured content through Ollama's async chat API."""
        selected_model = model or self.ollama_model
        request_timeout = timeout if timeout is not None else self.ai_timeout
        options = dict(generation_config or {})
        user_message: dict[str, Any] = {"role": "user", "content": user_prompt}
        if images:
            user_message["images"] = images
        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                user_message,
            ],
            "stream": False,
            "options": options,
        }
        if output_schema is not None:
            payload["format"] = output_schema

        try:
            async with httpx.AsyncClient(timeout=request_timeout) as client:
                response = await client.post(
                    f"{self.ollama_base_url}/api/chat",
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError("AI model request timed out") from exc
        except httpx.RequestError as exc:
            raise OllamaUnavailableError("AI model is unavailable") from exc

        if response.status_code >= 500:
            raise OllamaUnavailableError("AI model is unavailable")
        if response.status_code >= 400:
            raise OllamaClientError("AI model rejected the request")

        try:
            data = response.json()
            content = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            logger.warning(
                "AI provider response invalid reason=missing_generated_content "
                "model=%s status_code=%d",
                selected_model,
                response.status_code,
            )
            raise OllamaInvalidResponseError(
                "AI model returned an invalid response"
            ) from exc

        if content is None or not isinstance(content, (str, dict, list)):
            logger.warning(
                "AI provider response invalid reason=unsupported_content_type "
                "model=%s content_type=%s",
                selected_model,
                type(content).__name__,
            )
            raise OllamaInvalidResponseError(
                "AI model returned an invalid response"
            )

        finish_reason = data.get("done_reason")
        if finish_reason is None and data.get("done") is True:
            finish_reason = "stop"

        return OllamaGenerationResult(
            content=content,
            model=data.get("model") or selected_model,
            finishReason=finish_reason,
        )

    @staticmethod
    def clean_json(raw: str) -> str:
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            raw = match.group(0)
        return raw.strip()

    @staticmethod
    def clean_structured_json(raw: str) -> str:
        """Remove only an optional outer JSON code fence."""
        cleaned = raw.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
        return (fenced.group(1) if fenced else cleaned).strip()
