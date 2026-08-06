import os
import re
import time
from typing import Optional, Union

import httpx


class OllamaClient:
    def __init__(self):
        self.url = "https://openrouter.ai/api/v1/chat/completions"
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.vision_model = "qwen/qwen3-vl-32b-instruct"
        self.text_model = "qwen/qwen-2.5-7b-instruct"

        if not self.api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is not set."
            )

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

    @staticmethod
    def clean_json(raw: str) -> str:
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            raw = match.group(0)
        return raw.strip()