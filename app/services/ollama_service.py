import base64
import io
import json
import re

import httpx
from PIL import Image


class OllamaService:

    def __init__(self):
        self.url = "http://localhost:11434/api/generate"
        # Vision-capable model, used for image inputs (receipts). Pull it first: `ollama pull qwen2.5vl:7b`
        self.model = "qwen2.5vl:7b"
        # Lighter text-only model for plain-text tasks (e.g. transcript -> transaction).
        # No image involved here, so no need to pay the vision-model cost.
        # Pull it first: `ollama pull qwen2.5:3b`
        self.text_model = "qwen2.5:3b"
        self.max_dimension = 1280  # resize cap, longest side in px

    def _resize_image(self, image_path: str) -> bytes:
        """
        Resize the image so its longest side is at most self.max_dimension.
        Cuts vision-token count -> faster inference, with minimal accuracy loss.
        Leaves already-small images untouched.
        """
        with Image.open(image_path) as img:
            img = img.convert("RGB")  # drop alpha channel / weird color modes
            width, height = img.size
            longest_side = max(width, height)

            if longest_side > self.max_dimension:
                scale = self.max_dimension / longest_side
                new_size = (int(width * scale), int(height * scale))
                img = img.resize(new_size, Image.LANCZOS)

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue()

    async def _generate(self, prompt: str, images: list[str] | None = None, model: str | None = None) -> str:
        payload = {
            "model": model or self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",       # constrain decoding to valid JSON directly
            "keep_alive": "30m",    # keep model loaded in memory between requests
            "options": {
                "temperature": 0,
                "num_predict": 500  # schema is small, no need to allow long generations
            }
        }

        if images:
            payload["images"] = images

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                self.url,
                json=payload
            )

            response.raise_for_status()

            data = response.json()

            return data["response"]

    @staticmethod
    def _clean_json(raw: str) -> str:
        """
        Safety net in case format='json' still returns fences or stray text.
        """
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            raw = match.group(0)
        return raw.strip()

    async def extract_receipt(self, image_path: str) -> dict:
        resized_bytes = self._resize_image(image_path)
        image_b64 = base64.b64encode(resized_bytes).decode("utf-8")

        prompt = """
You are an expert receipt and invoice parser.

You will be given an IMAGE of a receipt or invoice, not text. Read the image
directly, including any Khmer, English, or mixed Khmer+English text.

IMPORTANT RULES

1. Read the text in the image carefully, correcting for blur, rotation, or low quality.
2. Never invent information. If a value is not visible or not legible, return an empty string.
3. Keep Khmer text exactly as written (do not translate it).
4. Detect both USD ($) and Cambodian Riel (KHR / ៛).
5. Extract every purchased item you can read.
6. Ignore store slogans, phone numbers, QR codes, cashier names, and unrelated text.
7. Total must be the FINAL amount paid, not subtotal or tax.
8. Quantity should be a number if available; otherwise use "1".
9. Price should be the item's total price.
10. Return ONLY valid JSON. No markdown, no code fences, no explanation.

Return this exact JSON schema:

{
    "merchant": "",
    "date": "",
    "time": "",
    "currency": "",
    "subtotal": "",
    "tax": "",
    "discount": "",
    "total": "",
    "payment_method": "",
    "items": [
        {
            "name": "",
            "quantity": "",
            "price": ""
        }
    ]
}
"""

        raw_response = await self._generate(prompt, images=[image_b64])
        cleaned = self._clean_json(raw_response)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw_response}"
            )

    async def extract_transaction(self, text: str) -> dict:

        prompt = f"""
You are a financial transaction extraction AI.

The input text may be:
- Khmer
- English
- Mixed Khmer and English

Extract the transaction and return ONLY valid JSON.

Schema:

{{
    "type": "expense" | "income",
    "category": "Food | Transport | Shopping | Salary | Bills | Entertainment | Health | Education | Investment | Gift | Other",
    "amount": 0
}}

Rules:
- Determine whether it is income or expense.
- Choose the closest category.
- Amount must be a number only.
- Return ONLY JSON.
- Do not explain anything.

Text:
{text}
"""

        raw_response = await self._generate(prompt, model=self.text_model)
        cleaned = self._clean_json(raw_response)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw_response}"
            )