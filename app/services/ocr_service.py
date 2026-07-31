import base64
import io
import json

from PIL import Image

from app.services.ollama_client import OllamaClient


class NotAReceiptError(ValueError):
    """Raised when the uploaded image is not a receipt/invoice."""
    pass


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

    def _validate_receipt_data(self, data: dict) -> None:
        """Raise NotAReceiptError if the parsed data doesn't look like a receipt."""

        # 1. Explicit model classification flag
        if not data.get("is_receipt", False):
            raise NotAReceiptError(
                "The uploaded image does not appear to be a receipt or invoice."
            )

        # 2. Sanity check: a real receipt should have at least a total or items
        total = str(data.get("total", "")).strip()
        items = data.get("items", [])
        has_items = isinstance(items, list) and any(
            str(item.get("name", "")).strip() for item in items
        )

        if not total and not has_items:
            raise NotAReceiptError(
                "Could not detect any receipt data (no total or items found). "
                "Please upload a clearer photo of a receipt or invoice."
            )

    async def extract_receipt(self, image_path: str) -> dict:
        
        resized_bytes = self._resize_image(image_path)
        image_b64 = base64.b64encode(resized_bytes).decode("utf-8")

        prompt = """
You are an expert receipt and invoice parser.

You will be given an IMAGE. First determine whether the image is a photo of a
RECEIPT or INVOICE (a document showing purchased items and/or a total amount
paid). It does NOT need to be a photo of a receipt/invoice — it could be a
photo of a person, a landscape, a random document, a screenshot, etc.

IMPORTANT RULES

1. If the image is NOT a receipt or invoice, set "is_receipt" to false and
   leave every other field as an empty string or empty list. Do not guess or
   fabricate data.
2. If the image IS a receipt or invoice, set "is_receipt" to true and extract
   the data below.
3. Read the text in the image carefully, correcting for blur, rotation, or low quality.
4. Never invent information. If a value is not visible or not legible, return an empty string.
5. Keep Khmer text exactly as written (do not translate it).
6. Detect both USD ($) and Cambodian Riel (KHR / ៛).
7. Extract every purchased item you can read.
8. Ignore store slogans, phone numbers, QR codes, cashier names, and unrelated text.
9. Total must be the FINAL amount paid, not subtotal or tax.
10. Quantity should be a number if available; otherwise use "1".
11. Price should be the item's total price.
12. Return ONLY valid JSON. No markdown, no code fences, no explanation.

Return this exact JSON schema:

{
    "is_receipt": false,
    "merchant": "",
    "date": "",
    "time": "",
    "currency": "",
    "subtotal": "",
    "category": "",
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
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw_response}"
            )

        self._validate_receipt_data(data)

        # Drop the internal flag before returning to callers, if desired
        data.pop("is_receipt", None)
        return data