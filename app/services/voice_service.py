import json
import re
from typing import Optional

from app.services.ollama_client import OllamaClient


class NotATransactionError(Exception):
    """Raised when the voice input is out of scope (not an expense/income transaction)."""

    REASON_MESSAGES = {
        "no_amount": "I didn't catch an amount. Please say how much you spent or received.",
        "not_financial": "This app only handles expense and income — that didn't sound like a transaction.",
        "vague_intent": "I couldn't tell if that was a purchase or income. Try saying it more directly, like 'I spent 5 dollars on coffee'.",
        "unclear_speech": "I couldn't clearly understand that. Could you repeat the amount and what it was for?",
        "unsupported_action": "This app only records expenses and income — it can't do transfers, balance checks, or other actions yet.",
    }
    DEFAULT_MESSAGE = "We only handle expense and income actions. Please try again with an amount and what it was for."

    def __init__(self, reason_code: str, raw_text: str):
        self.reason_code = reason_code
        self.raw_text = raw_text
        self.user_message = self.REASON_MESSAGES.get(reason_code, self.DEFAULT_MESSAGE)
        super().__init__(f"Out of scope [{reason_code}]: {raw_text!r}")


class TransactionValidationError(Exception):
    """Raised when the model returned JSON but it fails schema/business validation."""
    pass


VALID_TYPES = {"expense", "income"}
VALID_CATEGORIES = {
    "Food", "Transport", "Shopping", "Salary", "Bills",
    "Entertainment", "Health", "Education", "Investment", "Gift", "Other",
}
VALID_CURRENCIES = {"USD", "KHR"}
VALID_REASON_CODES = {
    "no_amount", "not_financial", "vague_intent", "unclear_speech", "unsupported_action"
}

# Known STT corruption patterns for Khmer number/currency words.
# These match by SHAPE (number-word + unit-word), not by hardcoded literal numbers,
# so they generalize across ពីរ/បួន/ប្រាំ/etc. rather than only fixing one number.
# Add new patterns here as you discover more failure modes in production logs.
KHMER_NUMBER_UNIT_REPAIRS = [
    # Number words losing their trailing consonant/sound before a unit word
    # (លាន=million, ពាន់=thousand, ម៉ឺន=10k, សែន=100k)
    (r"ពី(លាន|ពាន់|ម៉ឺន|សែន)", r"ពីរ\1"),      # ពី + unit -> ពីរ (2) + unit
    (r"បួ(លាន|ពាន់|ម៉ឺន|សែន)", r"បួន\1"),      # បួ + unit -> បួន (4) + unit
    (r"ប្រា(លាន|ពាន់|ម៉ឺន|សែន)", r"ប្រាំ\1"),  # ប្រា + unit -> ប្រាំ (5) + unit
    # Currency word garbling
    (r"បុលា|ដុលា|ដុល្លា(?!រ)", "ដុល្លារ"),      # -> ដុល្លារ (dollar)
    (r"រាល្ត្រ|រៀន(?=\s|$)", "រៀល"),            # -> រៀល (riel)
    # Common verb garbling
    (r"ចាច់", "ចាយ"),                            # -> ចាយ (spent)
]


def normalize_khmer_stt(text: str) -> str:
    """
    Apply lightweight regex-based repairs for known STT corruption patterns
    in Khmer voice transcripts, before sending to the extraction LLM.
    This is a patch layer, not a full STT fix — it only repairs known,
    observed failure modes. Log NotATransactionError cases and grow this
    list from real data over time.
    """
    normalized = text
    for pattern, replacement in KHMER_NUMBER_UNIT_REPAIRS:
        normalized = re.sub(pattern, replacement, normalized)
    return normalized


class VoiceService:

    def __init__(self):
        self.client = OllamaClient()

    async def extract_transaction(self, text: str) -> dict:
        normalized_text = normalize_khmer_stt(text)

        prompt = f"""
You are a financial transaction extraction AI built for a Cambodian personal finance app.

The input text comes from VOICE (speech-to-text), so expect it to be informal,
unpunctuated, or slightly mistranscribed. It may be:
- Khmer
- English
- Mixed Khmer and English (very common in real usage, e.g. "coffee ម្សិលមិញ ២ដុល្លារ")

=== VOICE-SPECIFIC QUIRKS ===
- Numbers may be spoken as words ("twenty five dollars", "ប្រាំ ដុល្លារ") — convert to digits.
- Filler words, false starts, or repeated words may appear ("uh", "like", "I mean",
  "គឺ", "អឺ", "ចឹង") — ignore them.
- No punctuation — infer meaning from context and word order.
- Minor speech-to-text errors (dropped words, homophones, garbled currency words) may
  occur — infer the most likely intended meaning rather than failing outright.

=== KHMER NUMBER WORDS (spoken) — map exactly, never guess ===
  មួយ=1, ពីរ=2, បី=3, បួន=4, ប្រាំ=5, ប្រាំមួយ=6, ប្រាំពីរ=7, ប្រាំបី=8, ប្រាំបួន=9, ដប់=10,
  ដប់មួយ=11, ម្ភៃ=20, សាមសិប=30, សែសិប=40, ហាសិប=50, ហុកសិប=60, ចិតសិប=70, ប៉ែតសិប=80, កៅសិប=90,
  មួយរយ=100, ពាន់=1000, ម៉ឺន=10000, សែន=100000
  Combine naturally: ដប់ប្រាំ=15, ម្ភៃប្រាំ=25, ពីររយ=200, ពីរម៉ឺន=20000.
  Never substitute a different number than what was actually spoken.

=== CURRENCY (critical — Cambodia uses both USD and Riel interchangeably) ===
  - USD signals: "ដុល្លារ", "dollar(s)", "$", "buck(s)"
  - Riel signals: "រៀល", "៛", or a bare large round number with no unit in a market/food/
    transport context (e.g. "ម្ភៃពាន់" alone in a food context usually means 20,000 riel,
    NOT 20,000 dollars — riel amounts are almost always in the thousands+ while dollar
    amounts for daily spending are almost always small, under ~100).
  - If currency is genuinely ambiguous but an amount is clearly stated, default to "USD"
    only if the number is small (<100) and no riel cue exists; otherwise default to "KHR".
  - Never invent an amount if no number was actually spoken.

=== CATEGORY GUIDANCE — infer from the item/activity, not just the verb ===
  Food:          ម្ហូប, បាយ, ផ្សារ (market/groceries), កាហ្វេ, ភេសជ្ជៈ, ភោជនីយដ្ឋាន, snack, coffee,
                 restaurant, street food, ដុត/អាំង (grill), noodles, drinks
  Transport:     ម៉ូតូឌុប (moto-taxi), តុកតុក/tuk-tuk, ឡានក្រុង (bus), ប្រេង/សាំង (fuel/gas),
                 ចតឡាន (parking), Grab, PassApp, taxi
  Shopping:      ទិញសម្លៀកបំពាក់ (clothes), ទំនិញអេឡិចត្រូនិច, ផ្សារទំនើប (supermarket non-food goods),
                 general purchases not tied to another category
  Bills:         ថ្លៃឈ្នួលផ្ទះ/ជួលផ្ទះ (rent), ថ្លៃភ្លើង (electricity), ថ្លៃទឹក (water),
                 ថ្លៃណិត/wifi (internet), ជាវទឹកលេខ/top-up ទូរស័ព្ទ (phone credit), phone bill
  Health:        គ្រូពេទ្យ (doctor), ថ្នាំ (medicine), មន្ទីរពេទ្យ (hospital), ឱសថស្ថាន (pharmacy),
                 checkup, vaccine
  Education:     ថ្លៃសាលា/សាលារៀន (school fees), សៀវភៅ (books), ថ្នាក់រៀន/tuition, course fee
  Entertainment: ភាពយន្ត (movies), game, streaming (Netflix), ខារ៉ាអូខេ, party
  Salary:        ប្រាក់ខែ, ប្រាក់បៀវត្សរ៍, salary, paycheck — only for INCOME
  Investment:    ភាគហ៊ុន (stocks), គ្រីបតូ (crypto), ការវិនិយោគ, savings deposit intended as investment
  Gift:          អំណោយ, ថវិកាជំនួយ, pocket money given or received as a gift
  If genuinely unclear, use "Other" rather than defaulting to "Shopping".

=== INCOME vs EXPENSE — determine from meaning, not keywords alone ===
  - Expense signals: ចំណាយ, ទិញ (bought), បង់ (paid for something), ចាយ, spent, cost me, gave, lost
  - Income signals: ទទួល (received), ចំណូល, ត្រូវបានផ្តល់ (was given), ប្រាក់ខែចូល (salary came in),
    earned, sold, got paid, deposited
  - Do NOT default to "expense" when unsure — weigh both possibilities from context.
  - Example: "boss paid me 200 dollars" -> income (money received), even though "paid" appears.

=== OUT-OF-SCOPE / NON-TRANSACTION VALIDATION (important) ===
This app ONLY handles two kinds of actions: recording an EXPENSE or recording an INCOME.
Anything else spoken by the user — questions, greetings, commands, unrelated topics,
vague statements with no amount — is OUT OF SCOPE and must be marked invalid.

Mark the input INVALID when any of these apply, and choose the matching reason_code:

  "no_amount"          -> No number/amount is mentioned or inferable at all.
  "not_financial"      -> The text is unrelated to money entirely (greeting, question,
                           weather, command, small talk, random noise/gibberish).
  "vague_intent"        -> Money is mentioned but with no clear amount or direction
                           (e.g. "I might buy something later", "how much is it").
  "unclear_speech"      -> The speech is too garbled/incomplete to determine a transaction,
                           even though it might have been financial in nature.
  "unsupported_action"  -> The text describes a financial concept this app does not track
                           (e.g. "transfer money to my friend", "check my balance",
                           "delete my last transaction", "set a budget") — expense/income
                           ONLY, not transfers, balance checks, or budget management.

When invalid, return ONLY:
{{
    "valid": false,
    "reason_code": "no_amount" | "not_financial" | "vague_intent" | "unclear_speech" | "unsupported_action"
}}

When valid, return ONLY:
{{
    "valid": true,
    "type": "expense" | "income",
    "category": "Food | Transport | Shopping | Salary | Bills | Entertainment | Health | Education | Investment | Gift | Other",
    "amount": 0,
    "currency": "USD" | "KHR"
}}

=== RULES ===
- Return ONLY valid JSON, nothing else — no explanation, no markdown fences.
- Amount must be a plain number (convert spoken numbers to digits exactly as spoken).
- Never guess an amount that wasn't spoken; if none was spoken, the input is invalid.

Text:
{normalized_text}
"""

        raw_response = await self.client.generate(prompt, model=self.client.text_model)
        cleaned = self.client.clean_json(raw_response)

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw_response}"
            )

        return self._validate(data, original_text=text)

    def _validate(self, data: dict, original_text: str) -> dict:
        if not isinstance(data, dict):
            raise TransactionValidationError(f"Expected a JSON object, got: {type(data)}")

        # Out-of-scope voice input
        if data.get("valid") is False:
            reason_code = data.get("reason_code")
            if reason_code not in VALID_REASON_CODES:
                reason_code = "not_financial"  # safe fallback if model returns junk
            raise NotATransactionError(reason_code, original_text)

        if data.get("valid") is not True:
            raise TransactionValidationError(
                f"Missing or invalid 'valid' field in model output: {data}"
            )

        tx_type = data.get("type")
        category = data.get("category")
        amount = data.get("amount")
        currency = data.get("currency")

        if tx_type not in VALID_TYPES:
            raise TransactionValidationError(f"Invalid type: {tx_type!r}")

        if category not in VALID_CATEGORIES:
            raise TransactionValidationError(f"Invalid category: {category!r}")

        if not isinstance(amount, (int, float)) or amount <= 0:
            raise TransactionValidationError(f"Invalid amount: {amount!r}")

        if currency not in VALID_CURRENCIES:
            raise TransactionValidationError(f"Invalid currency: {currency!r}")

        return {
            "type": tx_type,
            "category": category,
            "amount": amount,
            "currency": currency,
        }