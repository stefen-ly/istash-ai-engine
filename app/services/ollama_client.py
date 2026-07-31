import os
import re
import time

import httpx


class OllamaClient:
    def __init__(self):
        self.url = "https://openrouter.ai/api/v1/chat/completions"
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.vision_model = "qwen/qwen3-vl-32b-instruct"
        self.text_model = "qwen/qwen-2.5-7b-instruct"

        if not self.api_key:
            # Fail loudly at startup instead of silently sending "Bearer None"
            # and getting a confusing 401 deep inside a request later.
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is not set."
            )

    async def generate(
        self,
        prompt: str,
        images: list[str] | None = None,
        model: str | None = None,
        temperature: float = 0,
        max_tokens: int = 700,
        provider_sort: str = "throughput",  # "throughput" | "latency" | "price" | None
    ) -> str:
        if images:
            content = [{"type": "text", "text": prompt}]
            for img_b64 in images:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
                })
            messages = [{"role": "user", "content": content}]
        else:
            messages = [{"role": "user", "content": prompt}]

        payload = {
            "model": model or self.text_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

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
                f"elapsed={elapsed:.2f}s tokens_out={choice.get('index', '?')}"
            )

            # Warn (don't silently truncate) if the model hit the token limit —
            # this is exactly the failure mode that produces unparseable JSON
            # on long receipts with many line items.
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