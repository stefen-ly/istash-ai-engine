import base64
import io
import json

from PIL import Image

from app.services.ollama_client import OllamaClient


class OcrService:

    def __init__(self):
        self.client = OllamaClient()
        self.max_dimension = 1280

    def _resize_image(self, image_path: str) -> bytes:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            width, height = img.size
            longest_side = max(width, height)

            if longest_side > self.max_dimension:
                scale = self.max_dimension / longest_side
                new_size = (int(width * scale), int(height * scale))
                img = img.resize(new_size, Image.LANCZOS)

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue()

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

        raw_response = await self.client.generate(
            prompt, images=[image_b64], model=self.client.vision_model
        )
        cleaned = self.client.clean_json(raw_response)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw_response}"
            )