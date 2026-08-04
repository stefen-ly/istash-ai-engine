import json
import re
from typing import Literal, Union
from pydantic import BaseModel, Field

from app.services.ollama_client import OllamaClient


# --- 1. PYDANTIC SCHEMAS ---

class ValidTransactionResponse(BaseModel):
    valid: Literal[True] = Field(..., description="Must be true for valid expense/income")
    type: Literal["expense", "income"] = Field(..., description="Direction of money")
    category: Literal[
        "Food", "Transport", "Shopping", "Salary", "Bills",
        "Entertainment", "Health", "Education", "Investment", "Gift", "Other"
    ] = Field(..., description="Primary category based on Cambodian context")
    amount: float = Field(..., gt=0, description="Numeric amount spoken by user")
    currency: Literal["USD", "KHR"] = Field(..., description="USD or KHR")
    english_translation: str = Field(
        ..., description="Direct English translation of the spoken input (e.g., 'Bought shampoo for 10,000 Riel')"
    )
    item_detail: str = Field(
        ..., description="Specific item or service context (e.g., 'Toiletries / Shampoo')"
    )


class InvalidTransactionResponse(BaseModel):
    valid: Literal[False] = Field(..., description="Must be false for invalid input")
    reason_code: Literal[
        "no_amount", "not_financial", "vague_intent", "unclear_speech", "unsupported_action"
    ] = Field(..., description="Reason why input cannot be parsed")


class TransactionResultSchema(BaseModel):
    data: Union[ValidTransactionResponse, InvalidTransactionResponse] = Field(
        ..., discriminator="valid"
    )


# --- 2. EXCEPTIONS & CONSTANTS ---

class NotATransactionError(Exception):
    """Raised when the input is a well-formed model response indicating the
    transcript does NOT represent a valid transaction (e.g. no amount, unclear
    speech, not financial in nature). This is an expected, handled outcome —
    NOT a server/model failure — and should propagate to the router untouched
    so it can be returned as a normal 200 'out_of_scope' response.
    """
    REASON_MESSAGES = {
        "no_amount": "I didn't catch an amount. Please say how much you spent or received.",
        "not_financial": "This app only handles expense and income — that didn't sound like a transaction.",
        "vague_intent": "I couldn't tell if that was a purchase or income. Try saying it more directly.",
        "unclear_speech": "I couldn't clearly understand that. Could you repeat the amount and what it was for?",
        "unsupported_action": "This app only records expenses and income — it can't do transfers or balance checks.",
    }
    DEFAULT_MESSAGE = "We only handle expense and income actions. Please try again with an amount."

    def __init__(self, reason_code: str, raw_text: str):
        self.reason_code = reason_code
        self.raw_text = raw_text
        self.user_message = self.REASON_MESSAGES.get(reason_code, self.DEFAULT_MESSAGE)
        super().__init__(f"Out of scope [{reason_code}]: {raw_text!r}")


class TransactionValidationError(Exception):
    """Raised only for genuine model/schema failures — malformed JSON, output
    that doesn't conform to TransactionResultSchema, etc. This is an actual
    upstream/model error and should surface to the router as a 502.
    """
    pass


MIN_PLAUSIBLE_KHR = 100

# Expanded STT repairs for garbled audio & dialect variations
KHMER_NUMBER_UNIT_REPAIRS = [
    # --- 1. GARBLED WORDS (Fixing your exact transcript error) ---
    (r"ស័ពូ\s*កក្សក្យ|សាប៊ូ\s*កក្សក្យ|ស័ពូ\s*កក់សក់", "សាប៊ូកក់សក់"), # Fixes "shampoo" garbling
    (r"ជាមួយ\s*មក|ជាមួយ\s*ម៉ឺន|មួយ\s*មក", "មួយម៉ឺន"),               # Fixes "10,000" garbling

    # --- 2. NUMBER REPAIRS ---
    (r"ពី(លាន|ពាន់|ម៉ឺន|សែន)", r"ពីរ\1"),
    (r"បួ(លាន|ពាន់|ម៉ឺន|សែន)", r"បួន\1"),
    (r"ប្រា(លាន|ពាន់|ម៉ឺន|សែន)", r"ប្រាំ\1"),
    (r"ពីរំព័ន្ធ", "ពីរពាន់"),

    # --- 3. CURRENCY REPAIRS ---
    (r"បុលា|ដុលា|ដុល្លា(?!រ)", "ដុល្លារ"),
    (r"រាល្ត្រ|រៀន(?=\s|$)|មក\s*រៀល", "រៀល"),

    # --- 4. VERB REPAIRS ---
    (r"ចាច់", "ចាយ"),
]


def normalize_khmer_stt(text: str) -> str:
    normalized = text
    for pattern, replacement in KHMER_NUMBER_UNIT_REPAIRS:
        normalized = re.sub(pattern, replacement, normalized)
    return normalized


# --- 3. VOICE SERVICE ---

class VoiceService:

    def __init__(self):
        self.client = OllamaClient()

    async def extract_transaction(self, text: str) -> dict:
        normalized_text = normalize_khmer_stt(text)

        system_prompt = """
You are a highly precise financial extraction assistant built for a Cambodian personal finance app.
Extract transaction metadata, translate the input to clear English, and detail the specific item.

=== CAMBODIAN CURRENCY CONTEXT ===
1. Explicit currency spoken ("ដុល្លារ", "dollar", "$") -> USD.
2. Explicit currency spoken ("រៀល", "riel", "៛") -> KHR.
3. Spoken Khmer Numbers:
   - មួយ=1, ពីរ=2, បី=3, បួន=4, ប្រាំ=5, ដប់=10, ម្ភៃ=20, មួយរយ=100, ពាន់=1000, ម៉ឺន=10000, សែន=100000, លាន=1000000.
4. Implicit Currency Rules:
   - Unspecified numbers >= 1,000 -> KHR (e.g., "passapp 5000" -> 5000 KHR).
   - Unspecified numbers < 100 -> USD (e.g., "coffee 2.5" -> 2.5 USD).

=== COMMON SERVICES/ITEMS VOCABULARY (do not treat these as garbled) ===
These are common, valid Khmer words for everyday transactions — recognize them
confidently rather than flagging them as unclear:
   - កាត់សក់ = haircut (Health/Shopping/Other depending on context; treat as a service expense)
   - សាប៊ូកក់សក់ = shampoo
   - ប្រេងឥន្ធនៈ / សាំង = fuel/gas
   - កាហ្វេ = coffee
   - អាហារ = food/meal

=== WORKED EXAMPLES ===
Example 1 (valid):
Input: "កាត់សក់អស់មួយម៉ឺនរៀល"
Meaning: "Haircut cost ten thousand riel" — a clear, well-formed transaction.
Output: {"valid": true, "type": "expense", "category": "Health", "amount": 10000, "currency": "KHR", "english_translation": "Haircut cost 10,000 riel", "item_detail": "Haircut"}

Example 2 (invalid - no amount):
Input: "ខ្ញុំទិញកាហ្វេ"
Meaning: "I bought coffee" — no amount spoken.
Output: {"valid": false, "reason_code": "no_amount"}

Example 3 (invalid - truly unclear):
Input: "asdkj qwoiej xoxo"
Meaning: Not real words in any language.
Output: {"valid": false, "reason_code": "unclear_speech"}

=== CRITICAL: DO NOT GUESS OR INVENT DATA (read this carefully) ===
The input text comes from imperfect speech-to-text and MAY contain words that are
not real Khmer/English words, or garbled fragments where the speech-to-text engine
failed. You must NEVER paper over this by inventing a plausible-sounding answer.
However, do NOT mark ordinary, recognizable Khmer words as "unclear" just because
they are informal or colloquial — only use "unclear_speech" when the text truly
cannot be understood (nonsense syllables, fragments with no plausible meaning).

Specifically:
- NEVER invent an amount that is not clearly, unambiguously present as a spoken
  number in the text. Do NOT estimate a "typical" price for an item (e.g. do not
  guess "$2.50" for tea just because that sounds like a normal price) — if no
  number is clearly spoken, this is invalid with reason_code "no_amount".
- NEVER invent item_detail or english_translation details that are not directly
  supported by words actually present in the text (e.g. do not invent a quantity
  like "2 boxes" unless a quantity was actually spoken alongside a real item and
  a real unit).
- If the text contains words that are not real, recognizable Khmer or English
  words (garbled STT fragments, nonsense syllables), and you cannot confidently
  reconstruct what was meant, mark the input invalid with reason_code
  "unclear_speech" — do NOT guess your way to a clean-looking JSON output.
- A transaction should only be marked valid if a real item/action AND a real,
  clearly stated amount are both present. When in doubt between a recognizable
  common word (see vocabulary list above) and "unclear", prefer recognizing it.
  When in doubt between inventing an amount and marking "no_amount", prefer
  "no_amount". A wrong invented answer is worse than asking the user to repeat
  themselves — but so is rejecting a clear, valid transaction.

=== OUTPUT REQUIREMENTS (only when valid) ===
- english_translation: Accurate English translation of the spoken input. Do not
  add details (quantities, items, amounts) beyond what was actually said.
- item_detail: Precise details on what was bought/received, using only what was
  actually spoken (e.g. 'Toiletries / Shampoo', 'Motorcycle Fuel', 'Coffee / Beverage').
"""

        user_prompt = f"Transcript to process: {normalized_text}"

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "transaction_extraction",
                "strict": True,
                "schema": TransactionResultSchema.model_json_schema(),
            },
        }

        raw_response = await self.client.generate(
            prompt=user_prompt,
            system=system_prompt,
            model=self.client.text_model,
            response_format=response_format,
        )

        try:
            cleaned = self.client.clean_json(raw_response)
            result = TransactionResultSchema.model_validate_json(cleaned)
        except Exception as e:
            # Only genuine schema/parsing failures land here (malformed JSON,
            # response that doesn't conform to TransactionResultSchema, etc).
            print(f"[voice_service] Extraction failed: {e}\nRaw output: {raw_response}")
            raise TransactionValidationError(f"Model output violates JSON schema: {e}")

        # IMPORTANT: _validate is called OUTSIDE the try/except above.
        # It can legitimately raise NotATransactionError (e.g. reason_code
        # "unclear_speech", "no_amount") when the model correctly determines
        # the input isn't a valid transaction. That is an expected, handled
        # result — not a schema/model error — so it must propagate untouched
        # to the router's `except NotATransactionError` handler, which returns
        # a normal 200 "out_of_scope" response instead of a 502.
        return self._validate(result.data, original_text=text)

    def _validate(
        self,
        data: Union[ValidTransactionResponse, InvalidTransactionResponse],
        original_text: str
    ) -> dict:
        if isinstance(data, InvalidTransactionResponse) or data.valid is False:
            raise NotATransactionError(data.reason_code, original_text)

        if data.currency == "KHR" and data.amount < MIN_PLAUSIBLE_KHR:
            raise NotATransactionError("unclear_speech", original_text)

        return {
            "original_text": original_text,
            "english_translation": data.english_translation,
            "type": data.type.capitalize(),
            "category": f"{data.category} ({data.item_detail})",
            "amount": data.amount,
            "currency": data.currency,
        }