import json

from app.services.ollama_client import OllamaClient

# Fixed conversion rate for aggregating USD/KHR into one savings-rate calculation.
# TODO: replace with a live FX source if accuracy matters beyond rough advice.
USD_TO_KHR_RATE = 4100

# Tune these thresholds against real usage data once you have some.
OVERSPEND_CATEGORY_THRESHOLD = 0.35   # one category eating >35% of total expense
LOW_SAVINGS_THRESHOLD = 0.10          # saving less than 10% of income
HEALTHY_SAVINGS_THRESHOLD = 0.20      # saving 20%+ of income

VALID_CATEGORIES = {
    "Food", "Transport", "Shopping", "Salary", "Bills",
    "Entertainment", "Health", "Education", "Investment", "Gift", "Other",
}


class NoTransactionDataError(Exception):
    """Raised when there isn't enough transaction history to generate a recommendation."""

    MESSAGES = {
        "no_transactions": "You don't have any transactions yet. Add some expenses or income first, then ask for advice.",
        "no_expense_data": "You have income recorded but no expenses yet, so there's not much to analyze.",
    }

    def __init__(self, reason_code: str):
        self.reason_code = reason_code
        self.user_message = self.MESSAGES.get(
            reason_code, "Not enough data yet to give you a recommendation."
        )
        super().__init__(f"No data for recommendation: {reason_code}")


def _to_usd(amount: float, currency: str) -> float:
    if currency == "USD":
        return amount
    if currency == "KHR":
        return amount / USD_TO_KHR_RATE
    raise ValueError(f"Unknown currency: {currency}")


def analyze_transactions(transactions: list[dict]) -> dict:
    """
    Pure Python analysis — all arithmetic happens here, deterministically.
    The LLM never computes numbers; it only receives this output and phrases it.

    Each transaction dict expected shape: {type, category, amount, currency}
    """
    if not transactions:
        raise NoTransactionDataError("no_transactions")

    total_income_usd = 0.0
    total_expense_usd = 0.0
    category_totals_usd: dict[str, float] = {}

    for tx in transactions:
        amount_usd = _to_usd(tx["amount"], tx["currency"])
        if tx["type"] == "income":
            total_income_usd += amount_usd
        else:
            total_expense_usd += amount_usd
            category = tx.get("category", "Other")
            category_totals_usd[category] = category_totals_usd.get(category, 0.0) + amount_usd

    if total_expense_usd == 0 and total_income_usd > 0:
        raise NoTransactionDataError("no_expense_data")

    findings = []

    # --- Income vs expense balance ---
    if total_income_usd > 0:
        savings_rate = (total_income_usd - total_expense_usd) / total_income_usd
        if savings_rate < 0:
            findings.append({
                "type": "negative_balance",
                "expense_usd": round(total_expense_usd, 2),
                "income_usd": round(total_income_usd, 2),
            })
        elif savings_rate < LOW_SAVINGS_THRESHOLD:
            findings.append({
                "type": "low_savings",
                "savings_rate_pct": round(savings_rate * 100, 1),
            })
        elif savings_rate >= HEALTHY_SAVINGS_THRESHOLD:
            findings.append({
                "type": "healthy_savings",
                "savings_rate_pct": round(savings_rate * 100, 1),
            })
        # else: rate sits between LOW and HEALTHY thresholds — no finding needed,
        # it's a neutral/acceptable savings rate, nothing worth flagging.
    else:
        findings.append({
            "type": "no_income_recorded",
            "expense_usd": round(total_expense_usd, 2),
        })

    # --- Category concentration ---
    if total_expense_usd > 0:
        for category, amount_usd in category_totals_usd.items():
            share = amount_usd / total_expense_usd
            if share >= OVERSPEND_CATEGORY_THRESHOLD:
                findings.append({
                    "type": "category_overspend",
                    "category": category,
                    "share_pct": round(share * 100, 1),
                    "amount_usd": round(amount_usd, 2),
                })

    return {
        "total_income_usd": round(total_income_usd, 2),
        "total_expense_usd": round(total_expense_usd, 2),
        "category_totals_usd": {k: round(v, 2) for k, v in category_totals_usd.items()},
        "findings": findings,
    }


class RecommendationService:

    def __init__(self):
        self.client = OllamaClient()

    async def get_recommendation(self, transactions: list[dict], language: str = "en") -> dict:
        """
        transactions: list of {type, category, amount, currency} for the period
                      to analyze (Spring Boot sends these; no DB access needed here).
        language: "en" or "km" — controls the language of the generated advice.
        """
        analysis = analyze_transactions(transactions)  # raises NoTransactionDataError if empty

        if not analysis["findings"]:
            # Nothing noteworthy detected — skip the LLM call entirely, return a
            # neutral canned message. Saves a call and avoids the model inventing
            # something to say when there's genuinely nothing to flag.
            neutral_message = (
                "ចំណាយ និងចំណូលរបស់អ្នកមើលទៅមានតុល្យភាពល្អសម្រាប់រយៈពេលនេះ។"
                if language == "km" else
                "Your income and spending look balanced for this period — nothing stands out."
            )
            return {
                "summary": {
                    "total_income_usd": analysis["total_income_usd"],
                    "total_expense_usd": analysis["total_expense_usd"],
                    "category_totals_usd": analysis["category_totals_usd"],
                },
                "recommendations": [neutral_message],
            }

        prompt = self._build_prompt(analysis, language)
        raw_response = await self.client.generate(prompt, model=self.client.text_model)
        cleaned = self.client.clean_json(raw_response)

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw_response}"
            )

        recommendations = data.get("recommendations")
        if not isinstance(recommendations, list) or not all(isinstance(r, str) for r in recommendations):
            raise ValueError(f"Malformed recommendations field: {data}")

        return {
            "summary": {
                "total_income_usd": analysis["total_income_usd"],
                "total_expense_usd": analysis["total_expense_usd"],
                "category_totals_usd": analysis["category_totals_usd"],
            },
            "recommendations": recommendations,
        }

    def _build_prompt(self, analysis: dict, language: str) -> str:
        lang_instruction = (
            "Write the recommendations in Khmer (ភាសាខ្មែរ)."
            if language == "km" else
            "Write the recommendations in English."
        )

        return f"""
You are a friendly personal finance advisor for a Cambodian budgeting app.

You are given a structured analysis of a user's recent transactions — NOT the raw
transactions. Turn these facts into 2-4 short, warm, actionable recommendations.
Do not invent any numbers that aren't present in the data below — every number you
mention must come directly from the summary or findings.

{lang_instruction}
Keep each recommendation to one short sentence. Be encouraging, not judgmental —
this is someone's real personal spending; stay supportive even when flagging overspending.

=== FINANCIAL SUMMARY (USD equivalent) ===
Total income: {analysis['total_income_usd']}
Total expense: {analysis['total_expense_usd']}
Spending by category: {json.dumps(analysis['category_totals_usd'])}

=== DETECTED FINDINGS (already computed by rules — just phrase these naturally) ===
{json.dumps(analysis['findings'], indent=2)}

Finding type meanings:
  negative_balance    -> spent more than earned this period
  low_savings         -> savings rate below 10%, gently suggest cutting back somewhere
  healthy_savings     -> savings rate 20%+, congratulate them
  no_income_recorded  -> only expenses tracked, no income logged this period
  category_overspend  -> one category is taking up a large share of total spending

Return ONLY valid JSON, nothing else:
{{
    "recommendations": ["...", "...", "..."]
}}
"""