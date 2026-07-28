import base64
import io
import json
import os
import re

import httpx
from PIL import Image


class OllamaService:

    def __init__(self):
        # Was: self.url = "http://localhost:11434/api/generate"
        self.url = "https://openrouter.ai/api/v1/chat/completions"
        self.api_key = os.getenv("OPENROUTER_API_KEY")

        # Vision model: hosted Qwen3-VL-32B via OpenRouter.
        # NOTE: the original qwen2.5-vl-7b-instruct slug returned "no endpoints
        # found" -- it's been pulled from provider rotation. This one is
        # actively hosted and advertises robust OCR across 32 languages.
        # Still worth verifying Khmer specifically before fully committing.
        self.model = "qwen/qwen3-vl-32b-instruct"

        # Text-only model for transaction extraction from voice transcripts.
        # NOTE: qwen2.5:3b (your old local model) is not listed as a hosted
        # OpenRouter model as of writing. Using 7b here instead — still very
        # cheap per request, and this task is JSON extraction, not heavy
        # generation, so the larger model costs very little extra.
        self.text_model = "qwen/qwen-2.5-7b-instruct"

        self.max_dimension = 1280  # resize cap, longest side in px

    def _resize_image(self, image_path: str) -> bytes:
        """
        Resize the image so its longest side is at most self.max_dimension.
        Cuts image payload size -> faster upload + lower token cost, with
        minimal accuracy loss. Leaves already-small images untouched.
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
        """
        images: list of base64-encoded JPEG strings (no data: prefix needed,
        we build the data URL here).
        """
        if images:
            # Vision request: OpenAI-style content array with image_url data URLs.
            content = [{"type": "text", "text": prompt}]
            for img_b64 in images:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
                })
            messages = [{"role": "user", "content": content}]
        else:
            # Text-only request: plain string content works fine.
            messages = [{"role": "user", "content": prompt}]

        payload = {
            "model": model or self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 500,  # was num_predict
            # response_format removed: not all OpenRouter-hosted providers support
            # structured JSON output mode, and some return 400 when it's requested.
            # _clean_json() below already strips fences/stray text as a safety net.
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                self.url,
                json=payload,
                headers=headers,
            )

            if response.status_code != 200:
                # Temporary debug logging -- remove once things are stable.
                print("OPENROUTER ERROR RESPONSE:", response.text)

            response.raise_for_status()

            data = response.json()

            # OpenAI-style response shape, different from Ollama's {"response": ...}
            return data["choices"][0]["message"]["content"]

    @staticmethod
    def _clean_json(raw: str) -> str:
        """
        Safety net in case response_format still returns fences or stray text.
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

The input text comes from VOICE (speech-to-text), so expect it to be informal,
unpunctuated, or slightly mistranscribed. It may be:
- Khmer
- English
- Mixed Khmer and English

Handle voice-specific quirks:
- Numbers may be spoken as words ("twenty five dollars", "ប្រាំ ដុល្លារ") — convert to digits.
- Filler words, false starts, or repeated words may appear ("uh", "like", "I mean") — ignore them.
- There is no punctuation to rely on — infer meaning from context and word order.
- Minor speech-to-text errors (dropped words, homophones, garbled currency words like
  "បុលា" instead of "ដុល្លារ") may occur — infer the most likely intended meaning
  rather than failing or defaulting to a wrong number.

Khmer number words (spoken), for reference — map these exactly, do not guess:
  មួយ=1, ពីរ=2, បី=3, បួន=4, ប្រាំ=5, ប្រាំមួយ=6, ប្រាំពីរ=7, ប្រាំបី=8, ប្រាំបួន=9, ដប់=10,
  ដប់មួយ=11, ម្ភៃ=20, សាមសិប=30, សែសិប=40, ហាសិប=50, មួយរយ=100, ពាន់=1000
  Combine naturally: ដប់ប្រាំ=15, ម្ភៃប្រាំ=25, ពីររយ=200.
  Never substitute a different number than what was actually spoken.

Category guidance — infer from the item/activity mentioned, not just the verb:
  coffee, food, drinks, restaurant, snacks -> Food
  bus, taxi, tuk-tuk, fuel, gas -> Transport
  clothes, electronics, general purchases -> Shopping
  rent, electricity, water, internet, phone bill -> Bills
  doctor, medicine, hospital, pharmacy -> Health
  movies, games, streaming -> Entertainment
  If genuinely unclear, use "Other" rather than defaulting to "Shopping".

Determine income vs expense from meaning, not from keywords alone. Do not default
to "expense" when unsure — weigh both possibilities equally based on context:
- Expense signals: spent, bought, paid, paid for, cost me, gave, lost, ទិញ (bought)
- Income signals: received, got paid, earned, sold, was given, deposited, salary came in
- Example: "my boss paid me 200 dollars" -> income (money received), not expense,
  even though the word "paid" appears.

Extract the transaction and return ONLY valid JSON.

Schema:

{{
    "type": "expense" | "income",
    "category": "Food | Transport | Shopping | Salary | Bills | Entertainment | Health | Education | Investment | Gift | Other",
    "amount": 0
}}

Rules:
- Determine whether it is income or expense based on meaning, not just individual words.
- Choose the closest category based on the item or activity, not the verb.
- Amount must be a number only (convert spoken numbers to digits exactly as spoken).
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