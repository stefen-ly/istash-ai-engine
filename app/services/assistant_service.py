import json

from app.services.ollama_client import OllamaClient
from app.core.language import Language, get_language_instruction


RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "finance_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "suggestedActions": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["answer", "suggestedActions"],
            "additionalProperties": False,
        },
    },
}


class AssistantService:

    def __init__(self):
        self.client = OllamaClient()

    # ------------------------------------------------------------------
    # Data preparation (no business logic, no inference — just shaping
    # the already-verified data so the LLM only has to explain it)
    # ------------------------------------------------------------------
    def _prepare_prompt_data(self, summary) -> dict:
        """
        Prepare verified financial data for prompt construction.

        This method performs NO business logic. It does not calculate
        percentages, savings, trends, or category changes. It only sorts
        and packages values that are already present on `summary`.
        """
        sorted_categories = sorted(
            summary.categories,
            key=lambda c: c.amount,
            reverse=True,
        )

        top_categories = sorted_categories[:2]

        return {
            "period": summary.period,
            "currency": summary.currencyCode,
            "totalExpense": summary.totalExpense,
            "previousExpense": summary.previousPeriodExpense,
            "expenseChange": summary.expenseChange,
            "categories": sorted_categories,
            "top_categories": top_categories,
        }

    @staticmethod
    def _format_categories(categories, currency: str) -> str:
        return "\n".join(
            f"- {c.name}: {c.amount} {currency}" for c in categories
        )

    # ------------------------------------------------------------------
    # Public API — unchanged signature and return shape
    # ------------------------------------------------------------------
    async def explain_finances(
        self,
        question: str,
        summary,  # FinancialSummary Pydantic object
        lang: Language = "en",
    ) -> dict:

        data = self._prepare_prompt_data(summary)

        categories_str = self._format_categories(
            data["categories"], data["currency"]
        )
        top_categories_str = self._format_categories(
            data["top_categories"], data["currency"]
        )

        language_instruction = get_language_instruction(lang)

        prompt = f"""
You are iStash AI, a friendly personal finance assistant.

Your ONLY job is to explain the VERIFIED FINANCIAL DATA below in simple,
natural language, in response to the user's question. You are not a
calculator and not an analyst — every number and every ranking has already
been computed and verified upstream. Your role is explanation, not
computation or inference.

==================================================
LANGUAGE
==================================================

{language_instruction}

Category names must be reproduced exactly as given in the VERIFIED
FINANCIAL DATA section, character for character, even inside an
otherwise-Khmer sentence. Never translate, substitute, or invent a
category name.

==================================================
HARD RULES
==================================================

Never:
- invent numbers, categories, transactions, or trends
- recalculate totals, percentages, or differences
- reorder categories (they are already sorted highest to lowest)
- infer which category caused a change unless historical per-category
  comparison data is explicitly provided below (it currently is not)
- use subjective words like "small", "significant", "major", or "slight"
  unless that judgment is explicitly present in the provided data
- answer a question the provided data cannot support — instead, say
  plainly that the information is unavailable and note what would be
  needed to answer it

If historical per-category comparison data is NOT provided:
- do not claim any single category caused the total to increase or decrease
- do not say a specific category "increased" or "decreased"
- you may mention the top spending categories only as context, not as
  an explanation for the change

==================================================
INTENT
==================================================

Identify what the user is asking (e.g. total spending, a specific
category, why the total changed, which category to review, budgeting
advice, or something the data cannot answer) and answer only that,
using only the relevant fields below. Do not add unrelated information.

When the question is about total spending or why spending changed:
- state the total expense
- state the change vs the previous period, if provided
- include the top spending categories (given below) as context

==================================================
TONE
==================================================

Friendly, concise, professional, encouraging. Never blame or shame the
user's spending. Never exaggerate. Never sound robotic.

==================================================
RECOMMENDATIONS
==================================================

suggestedActions must come directly from the VERIFIED FINANCIAL DATA
below (e.g. reviewing or budgeting a specific listed category). Never
recommend financial products, investments, loans, or anything not
grounded in the provided data. Never infer future behavior. If no
data-grounded recommendation fits the question, return an empty array.

==================================================
VERIFIED FINANCIAL DATA
==================================================

Every value below has already been verified. Categories are already
sorted from highest spending to lowest spending. Use these values as-is.

Period: {data['period']}
Currency: {data['currency']}
Total Expense: {data['totalExpense']}
Previous Period Expense: {data['previousExpense']}
Expense Change: {data['expenseChange']}

All Categories (highest to lowest):
{categories_str}

Top Categories:
{top_categories_str}

==================================================
USER QUESTION
==================================================

{question}

==================================================
OUTPUT FORMAT
==================================================

Return ONLY valid JSON, no markdown, no extra text:

{{
    "answer": "",
    "suggestedActions": []
}}

- answer: 1-3 short sentences, answering exactly what was asked.
- suggestedActions: 0-3 items, each grounded in the data above.
"""

        raw = await self.client.generate(
            prompt,
            model=self.client.text_model,
            temperature=0,
            top_p=0.1,
            response_format=RESPONSE_FORMAT,
        )

        try:
            result = json.loads(self.client.clean_json(raw))
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw}"
            )

        return {
            "answer": result.get("answer", "").strip(),
            "suggestedActions": result.get("suggestedActions", []),
        }