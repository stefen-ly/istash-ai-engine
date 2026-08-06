import json
import re

from app.services.ollama_client import OllamaClient


# ----------------------------------------------------------------------
# Category evidence mapping
#
# Each concept maps to:
#   - aliases: possible category names in the DB (English + Khmer) used
#     to match against `allowed_categories`
#   - type: "EXPENSE" or "INCOME" — which transaction type this concept
#     is valid for, used as a hard constraint
#   - keywords: explicit evidence words/phrases (English + Khmer)
#
# Only title and description count as strong evidence for the keyword
# pre-filter. Merchant name alone is never sufficient — per spec, it is
# weak evidence only, so a merchant-only keyword hit does NOT short-
# circuit the AI call; it's left for the AI's fuller reasoning.
# ----------------------------------------------------------------------
CATEGORY_CONCEPTS: dict[str, dict] = {
    "food": {
        "aliases": {"food", "អាហារ"},
        "type": "EXPENSE",
        "keywords": [
            "coffee", "restaurant", "meal", "meals", "food", "drink", "grocery",
            "groceries",
            "កាហ្វេ", "ភោជនីយដ្ឋាន", "ម្ហូប", "បាយ", "អាហារ",
        ],
    },
    "transport": {
        "aliases": {"transport", "transportation", "ធ្វើដំណើរ"},
        "type": "EXPENSE",
        "keywords": [
            "grab", "passapp", "taxi", "fuel", "gasoline", "bus",
            "តាក់ស៊ី", "ប្រេង", "ធ្វើដំណើរ",
        ],
    },
    "bills": {
        "aliases": {"bills", "វិក្កយបត្រ"},
        "type": "EXPENSE",
        "keywords": [
            "electricity", "water", "internet", "phone bill", "rent",
            "អគ្គិសនី", "ទឹក", "អ៊ីនធឺណិត", "ថ្លៃជួល",
        ],
    },
    "health": {
        "aliases": {"health", "សុខភាព"},
        "type": "EXPENSE",
        "keywords": [
            "medicine", "doctor", "hospital",
            "ថ្នាំ", "គ្រូពេទ្យ", "មន្ទីរពេទ្យ",
        ],
    },
    "education": {
        "aliases": {"education", "ការអប់រំ"},
        "type": "EXPENSE",
        "keywords": [
            "school", "course", "tuition", "book",
            "សាលា", "វគ្គសិក្សា", "សៀវភៅ",
        ],
    },
    # Salary is deliberately narrow: only explicit payroll-style evidence
    # counts. A company/merchant/employer name is never sufficient on its
    # own — this concept is only checked against INCOME candidates.
    "salary": {
        "aliases": {"salary", "ប្រាក់ខែ"},
        "type": "INCOME",
        "keywords": [
            "salary", "payroll", "paycheck", "wage", "monthly salary", "bonus",
            "ប្រាក់ខែ", "ប្រាក់ឈ្នួល", "បើកប្រាក់ខែ",
        ],
    },
}

OTHER_ALIASES = {"other", "ផ្សេងៗ"}


def _normalize_name(name: str) -> str:
    """Lowercase, strip, and collapse internal whitespace for comparison."""
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def _text_contains_keyword(text: str, keyword: str) -> bool:
    """
    Case-insensitive contains check for ASCII keywords; exact substring
    check for Khmer keywords (Khmer has no case).
    """
    if keyword.isascii():
        return keyword.lower() in text.lower()
    return keyword in text


def _keyword_prefilter(
    strong_text: str,
    transaction_type: str,
    candidates: list,
) -> tuple[object, str] | None:
    """
    Attempt to resolve the category from strong keyword evidence alone
    (title + description ONLY — merchant name is excluded here since it
    is weak evidence per spec and must go through full AI reasoning).

    Returns (matched_candidate, matched_keyword) if exactly one concept
    matched, otherwise None (ambiguous or no match -> fall through to AI).
    """
    matches: dict[str, tuple[object, str]] = {}

    for candidate in candidates:
        candidate_norm = _normalize_name(candidate.name)

        for concept, config in CATEGORY_CONCEPTS.items():
            if config["type"] != transaction_type:
                continue
            if candidate_norm not in config["aliases"]:
                continue

            for keyword in config["keywords"]:
                if _text_contains_keyword(strong_text, keyword):
                    matches[concept] = (candidate, keyword)
                    break

    if len(matches) == 1:
        return next(iter(matches.values()))

    return None


def _find_category_by_name(name: str, candidates: list):
    """
    Normalized lookup: case-insensitive, whitespace-collapsed exact match
    first, then a loose contains-match fallback. Works for Khmer and
    English category names.
    """
    if not name:
        return None

    target = _normalize_name(name)

    for c in candidates:
        if _normalize_name(c.name) == target:
            return c

    for c in candidates:
        c_norm = _normalize_name(c.name)
        if target in c_norm or c_norm in target:
            return c

    return None


def _get_other_category(candidates: list):
    return next(
        (c for c in candidates if _normalize_name(c.name) in OTHER_ALIASES),
        candidates[0],
    )


def _is_salary_like(name: str) -> bool:
    return _normalize_name(name) in CATEGORY_CONCEPTS["salary"]["aliases"]


class CategoryService:

    def __init__(self):
        self.client = OllamaClient()

    async def predict_category(
        self,
        transaction_type: str,
        title: str,
        merchant_name: str | None,
        description: str | None,
        allowed_categories,
    ) -> dict:

        transaction_type = transaction_type.upper()

        candidates = [
            c for c in allowed_categories
            if c.categoryType.upper() == transaction_type
        ]

        if not candidates:
            raise ValueError("No categories available for this transaction type")

        # Strong evidence only: title + description. Merchant is
        # deliberately excluded from the pre-filter — it's weak evidence
        # per spec and must go through full AI reasoning, never shortcut.
        strong_text = " ".join(part for part in [title, description] if part)

        # ------------------------------------------------------------
        # 1. Keyword pre-filter — skip the AI call for obvious cases
        #    backed by title/description evidence only
        # ------------------------------------------------------------
        prefilter_result = _keyword_prefilter(strong_text, transaction_type, candidates)
        if prefilter_result is not None:
            matched, keyword = prefilter_result
            return {
                "suggestedCategoryId": matched.id,
                "suggestedCategoryName": matched.name,
                "confidence": 0.97,
                "reason": f"Contains '{keyword}', matching {matched.name}.",
                "modelVersion": "keyword-prefilter",
            }

        # ------------------------------------------------------------
        # 2. AI classification for anything not resolved by keywords
        # ------------------------------------------------------------
        category_names = "\n".join(f"- {c.name}" for c in candidates)

        prompt = f"""
You are a strict financial transaction classifier for a Cambodian expense
app. You are NOT a chatbot. This is a financial application — an
incorrect category is worse than answering "Other". Prefer uncertainty
over hallucination.

The transaction text may be in Khmer, English, or mixed Khmer and
English. Read and understand Khmer text directly.

==================================================
CORE PRINCIPLE
==================================================

NEVER infer facts that are not explicitly present in the text.

A merchant/company name does NOT mean Salary or income.
A person's name does NOT mean salary.
A large amount does NOT mean salary.
Missing or vague information must NOT be guessed — select "Other" instead.

==================================================
1. TRANSACTION TYPE IS A HARD CONSTRAINT
==================================================

Transaction type: {transaction_type}

You may ONLY select a category from the ALLOWED CATEGORIES list below.
Never select a category that conflicts with the transaction type.

==================================================
2. EVIDENCE WEIGHT
==================================================

Title: strong evidence.
Description: strong evidence.
Merchant name: weak evidence ONLY. Never classify based on merchant
name alone.

Example:
Type: EXPENSE
Merchant: "ABC Company Ltd"
Correct category_name: Other
Incorrect category_name: Salary
Correct reason: "មិនមានព័ត៌មានបញ្ជាក់អំពីប្រាក់ខែ ឬចំណូល"

==================================================
3. SALARY RULES (INCOME transactions only)
==================================================

Only select Salary if the text explicitly contains one of:
English: salary, payroll, paycheck, wage, monthly salary, bonus
Khmer: ប្រាក់ខែ, ប្រាក់ឈ្នួល, បើកប្រាក់ខែ

Do NOT select Salary because a company name, employer name, or a
transfer from a company exists.

Example:
"Received salary from ABC Company" => Salary
"Paid ABC Company" => NOT Salary

==================================================
4. REASON RULES
==================================================

The reason must describe ONLY the evidence actually found in the text —
a specific word or phrase. Never state or imply an assumption.

Allowed: "Contains 'coffee', matching Food category"
Not allowed: "ABC Company is a salary company" (no such evidence exists)

Use Khmer if the transaction text was mostly Khmer, otherwise English.

==================================================
5. CONFIDENCE RULES
==================================================

Confidence must reflect evidence strength, not certainty of tone:
0.95-1.0: explicit keyword match in title or description.
0.7-0.9: strong contextual evidence, but not a direct keyword.
0.4-0.6: weak evidence (e.g. only merchant name suggests it).
0.1-0.3: no clear evidence — this should normally mean category_name
         is "Other".

Never output 1.0 confidence without explicit keyword evidence.

==================================================
TRANSACTION
==================================================

Title: {title}
Merchant: {merchant_name or "N/A"}
Description: {description or "N/A"}

==================================================
ALLOWED CATEGORIES
==================================================

{category_names}

==================================================
OUTPUT
==================================================

Return ONLY this JSON, no markdown, no extra text, no extra fields:

{{
    "category_name": "",
    "confidence": 0.0,
    "reason": ""
}}

category_name MUST exactly match one of the allowed categories above.
"""

        raw = await self.client.generate(
            prompt,
            model=self.client.text_model,
            temperature=0,
            top_p=0.1,
        )

        try:
            result = json.loads(self.client.clean_json(raw))
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw}"
            )

        return self._validate_ai_result(result, transaction_type, candidates)

    # ------------------------------------------------------------------
    # Backend validation — never trust the AI's output directly.
    #
    #   1. Validate JSON            -> handled by caller (json.loads above)
    #   2. Validate category exists -> _find_category_by_name
    #   3. Validate type match      -> _is_salary_like / concept type check
    #   4. Validate confidence range-> clamp(0, 1)
    #   5. Reject impossible result -> fall back to "Other", confidence 0.1
    # ------------------------------------------------------------------
    def _validate_ai_result(
        self,
        result: dict,
        transaction_type: str,
        candidates: list,
    ) -> dict:
        predicted_name = str(result.get("category_name", "")).strip()
        reason = str(result.get("reason", "")).strip() or "Category predicted by AI."

        try:
            confidence = float(result.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        # Hard rule: EXPENSE can never be Salary, no matter what the
        # model said or how confident it claimed to be.
        if transaction_type == "EXPENSE" and _is_salary_like(predicted_name):
            other = _get_other_category(candidates)
            return {
                "suggestedCategoryId": other.id,
                "suggestedCategoryName": other.name,
                "confidence": 0.1,
                "reason": "Category conflicts with expense transaction type",
                "modelVersion": self.client.text_model,
            }

        matched = _find_category_by_name(predicted_name, candidates)

        if matched is None:
            # Category doesn't exist in the allowed list at all —
            # reject the prediction rather than guess.
            other = _get_other_category(candidates)
            return {
                "suggestedCategoryId": other.id,
                "suggestedCategoryName": other.name,
                "confidence": 0.1,
                "reason": "AI category not in allowed list; no confident match found",
                "modelVersion": self.client.text_model,
            }

        return {
            "suggestedCategoryId": matched.id,
            "suggestedCategoryName": matched.name,
            "confidence": confidence,
            "reason": reason,
            "modelVersion": self.client.text_model,
        }