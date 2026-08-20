import asyncio
import base64
import io
import json
import logging
import os
import re

import httpx
import pytesseract
from PIL import Image

from app.services.ollama_client import OllamaClient

logger = logging.getLogger("app.ocr")

GOOGLE_VISION_ANNOTATE_URL = "https://vision.googleapis.com/v1/images:annotate"
_NUMERIC_PATTERN = re.compile(r"\d[\d,.]*")
_CURRENCY_CODES = {
    "$": "USD", "us$": "USD", "usd": "USD",
    "៛": "KHR", "khr": "KHR", "riel": "KHR",
}

# Keywords that typically precede a receipt's final total, in the OCR
# ground-truth text. Used only to cross-check the model's "total" field,
# in English and the Khmer terms actually seen on local receipts.
_TOTAL_KEYWORDS = (
    "total", "grand total", "amount due", "net total", "total due",
    "សរុប", "ត្រូវទូទាត់", "ត្រូវបង់",
)
_MONEY_PATTERN = re.compile(r"\d[\d,]*\.?\d*")
_DATE_PATTERN = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b")

# Below this, extract_receipt rejects the result as too unreliable to
# return rather than handing back data likely to be wrong or incomplete.
_CONFIDENCE_THRESHOLD = 0.45


def _numeric_only(value) -> str:
    """Strip units/currency symbols/text, keeping the first numeric run
    (e.g. "1 ស៊ី" -> "1", "7.00 $" -> "7.00"). Model prompt instructions
    aren't 100% reliable, so this is enforced here rather than trusted."""
    match = _NUMERIC_PATTERN.search(str(value or ""))
    return match.group(0) if match else ""


def _currency_code(value) -> str:
    """Normalize to a bare currency code ("USD"/"KHR"), stripping symbols
    the model may have used instead (e.g. "$" -> "USD", "៛" -> "KHR")."""
    s = str(value or "").strip()
    if not s:
        return ""
    known = _CURRENCY_CODES.get(s.lower())
    if known:
        return known
    if "$" in s:
        return "USD"
    if "៛" in s:
        return "KHR"
    return re.sub(r"[^A-Za-z]", "", s).upper()


class NotAReceiptError(ValueError):
    """Raised when the uploaded image is not a receipt/invoice."""
    pass


class OcrService:

    def __init__(self):
        self.client = OllamaClient()
        # Khmer glyphs stack subscript ("coeng") consonants below the base
        # character; aggressive downscale/compression collapses those strokes
        # and causes garbled transcriptions, so we keep more resolution and
        # quality than a typical OCR pipeline would need for Latin script.
        # Used for Tesseract, which does the actual Khmer glyph reading.
        self.max_dimension = 2200
        # The local vision model no longer reads Khmer glyphs itself (it
        # copies them verbatim from the Tesseract ground truth) -- its only
        # job is layout matching, so a much smaller image is enough and cuts
        # image-token count (and cold inference time) substantially.
        self.model_max_dimension = 1536
        # General vision LLMs are unreliable at reading Khmer glyphs (a
        # low-resource script for them). Google Cloud Vision's dedicated text
        # detector is much stronger at raw character recognition, so we use
        # it as a ground-truth text source and let the LLM's job be
        # structuring/matching rather than re-reading Khmer pixels itself.
        self.google_vision_api_key = os.getenv("GOOGLE_VISION_API_KEY")
        # Set once Google Vision fails with a persistent (4xx) error, e.g.
        # billing not enabled, so we stop paying a network round trip on
        # every request for a call we already know will fail.
        self._google_vision_disabled = False

    async def _dedicated_ocr_text(self, image_bytes: bytes) -> str | None:
        """Run the image through Google Cloud Vision's document text
        detection and return the raw extracted text, or None if unavailable
        (missing key, request failure, etc.) so callers can fall back
        gracefully to image-only extraction."""
        if not self.google_vision_api_key or self._google_vision_disabled:
            return None

        payload = {
            "requests": [
                {
                    "image": {"content": base64.b64encode(image_bytes).decode("utf-8")},
                    "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
                    "imageContext": {"languageHints": ["km", "en"]},
                }
            ]
        }

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    GOOGLE_VISION_ANNOTATE_URL,
                    params={"key": self.google_vision_api_key},
                    json=payload,
                )
            if 400 <= response.status_code < 500:
                logger.warning(
                    "Google Vision OCR disabled after client error: %s",
                    response.text,
                )
                self._google_vision_disabled = True
                return None
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Google Vision OCR request failed: %s", exc)
            return None

        result = (data.get("responses") or [{}])[0]
        if "error" in result:
            logger.warning("Google Vision OCR returned an error: %s", result["error"])
            return None

        text = (result.get("fullTextAnnotation") or {}).get("text", "").strip()
        return text or None

    async def _tesseract_text(self, image_bytes: bytes) -> str | None:
        """Run Tesseract (Khmer + English) locally as a free ground-truth
        text source, used when Google Vision isn't configured. Tesseract is
        CPU-bound, so it runs off the event loop."""

        def _run() -> str:
            with Image.open(io.BytesIO(image_bytes)) as img:
                return pytesseract.image_to_string(img, lang="khm+eng")

        try:
            text = await asyncio.to_thread(_run)
        except Exception as exc:
            logger.warning("Tesseract OCR failed: %s", exc)
            return None

        return text.strip() or None

    def _resize_image(self, image_path: str, max_dimension: int | None = None, quality: int = 95) -> bytes:
        max_dimension = max_dimension or self.max_dimension
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            width, height = img.size
            longest_side = max(width, height)

            if longest_side > max_dimension:
                scale = max_dimension / longest_side
                new_size = (int(width * scale), int(height * scale))
                img = img.resize(new_size, Image.LANCZOS)

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=quality)
            return buffer.getvalue()

    def _validate_receipt_data(self, data: dict) -> None:
        """Raise NotAReceiptError if the parsed data doesn't look like a receipt."""

        # A real receipt should have at least a total or items. Treat the
        # model's own "is_receipt" flag as one signal, not an absolute veto:
        # it can come back false while total/items were still extracted
        # correctly (an inconsistent hedge, seen in practice), and rejecting
        # data the model actually read would be worse than trusting it here.
        total = str(data.get("total", "")).strip()
        items = data.get("items", [])
        has_items = isinstance(items, list) and any(
            str(item.get("name", "")).strip() for item in items
        )

        if not data.get("is_receipt", False) and not total and not has_items:
            raise NotAReceiptError(
                "The uploaded image does not appear to be a receipt or invoice."
            )

        if not total and not has_items:
            raise NotAReceiptError(
                "Could not detect any receipt data (no total or items found). "
                "Please upload a clearer photo of a receipt or invoice."
            )

    @staticmethod
    def _parse_ocr_text(text: str) -> dict:
        """Independently extract candidate fields from the raw dedicated-OCR
        text (Google Vision/Tesseract ground truth). This is a cross-check
        signal for the confidence score below -- the model's structured
        output remains the source of truth for the returned data, this
        never overwrites it."""
        lines = [line.strip() for line in text.splitlines() if line.strip()]

        total_candidates: list[str] = []
        for line in lines:
            low = line.lower()
            if any(kw in low for kw in _TOTAL_KEYWORDS):
                total_candidates.extend(_MONEY_PATTERN.findall(line))

        currency_hint = None
        if "$" in text or re.search(r"\busd\b", text, re.IGNORECASE):
            currency_hint = "USD"
        elif "៛" in text or re.search(r"\bkhr\b|riel", text, re.IGNORECASE):
            currency_hint = "KHR"

        return {
            "total_candidates": total_candidates,
            "has_date": bool(_DATE_PATTERN.search(text)),
            "currency_hint": currency_hint,
        }

    def _compute_confidence(self, data: dict, ocr_text: str | None) -> tuple[float, list[str]]:
        """Score how complete/trustworthy the parsed receipt looks, using
        field completeness, item/total arithmetic, and (when available) a
        cross-check against the independent OCR ground-truth text. Returns
        (score in [0, 1], list of human-readable reasons for points lost)."""
        score = 0.0
        weight_total = 0.0
        warnings: list[str] = []

        def check(weight: float, ok: bool, warning: str | None = None) -> None:
            nonlocal score, weight_total
            weight_total += weight
            if ok:
                score += weight
            elif warning:
                warnings.append(warning)

        total = str(data.get("total", "")).strip()
        items = [item for item in data.get("items", []) if isinstance(item, dict)]
        valid_items = [
            item for item in items
            if str(item.get("name", "")).strip() and str(item.get("price", "")).strip()
        ]

        check(0.3, bool(total), "no total amount extracted")
        check(0.25, bool(valid_items), "no line items with both name and price")
        check(0.15, bool(str(data.get("merchant", "")).strip()), "no merchant name extracted")
        check(0.1, bool(str(data.get("currency", "")).strip()), "no currency detected")

        if valid_items and total:
            try:
                item_sum = sum(float(item["price"]) for item in valid_items)
                target = float(str(data.get("subtotal") or total))
                close = target == 0 or abs(item_sum - target) / max(target, 1) <= 0.15
                check(0.1, close, "item prices don't add up to the subtotal/total")
            except (ValueError, TypeError):
                pass  # non-numeric price/total -- can't validate arithmetic, don't penalize

        if ocr_text:
            candidates = self._parse_ocr_text(ocr_text)
            if total:
                found = total in ocr_text or any(
                    _numeric_only(c) == total for c in candidates["total_candidates"]
                )
                check(0.1, found, "model's total not found anywhere in the OCR ground-truth text")

        return (score / weight_total if weight_total else 0.0), warnings

    async def _run_vision_model(self, prompt: str, image_b64: str) -> dict:
        """Run the structuring step. OpenRouter's cloud vision model is
        primary in every environment; the local Ollama model
        (qwen2.5vl:7b) is fallback-only, used when the cloud call fails,
        because local inference is ~40s+ on a simple receipt versus a few
        seconds over the cloud API."""
        try:
            content = await self.client.generate(
                prompt,
                images=[image_b64],
                model=self.client.vision_model,
                max_tokens=1500,
            )
            return self._parse_model_json(content)
        except Exception as exc:
            logger.warning(
                "Cloud vision model failed (%s), falling back to local qwen2.5vl:7b",
                exc,
            )

        result = await self.client.generate_structured(
            system_prompt="You are a meticulous OCR assistant. Follow "
            "the user's instructions exactly and return only valid JSON.",
            user_prompt=prompt,
            model=self.client.local_vision_model,
            images=[image_b64],
            # Local CPU/GPU vision inference is slower than a cloud API
            # and varies with receipt complexity (~40s seen on a simple
            # 6-item receipt) — give it more headroom than the default.
            timeout=150.0,
        )
        if isinstance(result.content, (dict, list)):
            return result.content
        return self._parse_model_json(str(result.content))

    def _parse_model_json(self, content: str) -> dict:
        cleaned = self.client.clean_json(content)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{content}"
            )

    async def extract_receipt(self, image_path: str) -> dict:

        resized_bytes = self._resize_image(image_path)
        dedicated_ocr_text = await self._dedicated_ocr_text(resized_bytes)
        if not dedicated_ocr_text:
            dedicated_ocr_text = await self._tesseract_text(resized_bytes)

        # The vision model only needs to work out layout now that Khmer text
        # comes from the ground-truth OCR above, so send it a smaller image.
        model_bytes = self._resize_image(image_path, max_dimension=self.model_max_dimension, quality=85)
        image_b64 = base64.b64encode(model_bytes).decode("utf-8")

        prompt = """You are a receipt/invoice parser. Given an IMAGE, decide if it shows a
RECEIPT or INVOICE (purchased items and/or a total paid) or something else
(a person, landscape, random document, screenshot, etc).

Rules:
- Not a receipt: set "is_receipt" false, leave every other field empty/[].
- Is a receipt: set "is_receipt" true, extract the fields below.
- Never invent data; leave a field empty if illegible.
- Keep Khmer text exactly as written, do not translate.
- "currency": a code only ("USD" or "KHR"), never a symbol.
- "quantity", "price", "total", "subtotal": numbers only, no symbols/units
  (e.g. "7.00" not "$7.00" or "7.00 $"; quantity "2" not "2 UNIT").
- "total" is the FINAL amount paid, not subtotal or tax.
- Ignore slogans, phone numbers, QR codes, cashier names, unrelated text.
- Output ONLY the JSON below. No markdown, no explanation.

{"is_receipt": false, "merchant": "", "date": "", "time": "", "currency": "", "subtotal": "", "category": "", "tax": "", "discount": "", "total": "", "payment_method": "", "items": [{"name": "", "quantity": "", "price": ""}]}
"""

        if dedicated_ocr_text:
            prompt += f"""
A dedicated OCR engine already read this same image and is more reliable
than you at exact Khmer character recognition:
---
{dedicated_ocr_text}
---
For Khmer text fields (item names, merchant, etc), copy the matching phrase
above VERBATIM instead of re-reading the glyphs yourself. Use the IMAGE only
for layout: which numbers belong to which item row, and reading order.
"""

        data = await self._run_vision_model(prompt, image_b64)

        self._validate_receipt_data(data)

        for item in data.get("items", []):
            if isinstance(item, dict):
                item["quantity"] = _numeric_only(item.get("quantity"))
                item["price"] = _numeric_only(item.get("price"))

        data["currency"] = _currency_code(data.get("currency"))
        data["total"] = _numeric_only(data.get("total"))
        data["subtotal"] = _numeric_only(data.get("subtotal"))

        confidence, warnings = self._compute_confidence(data, dedicated_ocr_text)
        if confidence < _CONFIDENCE_THRESHOLD:
            logger.warning(
                "Rejected low-confidence receipt extraction (%.2f): %s",
                confidence, warnings,
            )
            raise NotAReceiptError(
                "Could not confidently read this receipt (" + "; ".join(warnings) + "). "
                "Please upload a clearer photo."
            )
        logger.info("Receipt extraction confidence: %.2f", confidence)

        # Drop the internal flag before returning to callers, if desired
        data.pop("is_receipt", None)
        return data