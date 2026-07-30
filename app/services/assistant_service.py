import json

from app.services.ollama_client import OllamaClient


class AssistantService:

    def __init__(self):
        self.client = OllamaClient()

    async def explain_finances(
        self,
        question: str,
        summary,  # FinancialSummary Pydantic object
    ) -> dict:

        categories_str = "\n".join(
            f"- {c.name}: {c.amount} {summary.currencyCode}"
            for c in summary.categories
        )

        prompt = f"""
You are a financial assistant AI helping a user understand their spending.

You must ONLY use the numbers provided below. Never invent, estimate, or
assume any amount not explicitly given. Your job is to EXPLAIN the numbers
in plain language, not to recalculate or second-guess them.

The user's question may be in Khmer, English, or mixed Khmer and English.
Answer in the same language as the question. If Khmer, write natural,
simple, everyday Khmer — the way a normal Cambodian person speaks, not
stiff or literal translation. If the question is mixed, answer primarily
in Khmer with English terms where natural.

If answering in Khmer, use these EXACT terms — do not invent alternate words:
- category -> ប្រភេទចំណាយ
- expense / spending -> ចំណាយ
- income -> ចំណូល
- increase -> កើនឡើង
- decrease -> ថយចុះ
- compared to last month -> បើធៀបនឹងខែមុន
- budget -> ថវិកា
- total -> សរុប
- month -> ខែ
- review / check -> ពិនិត្យមើល
- set a budget -> កំណត់ថវិកា

Keep sentences short and direct. Never invent a made-up word for a category
— always refer to a category by its actual name given below (e.g. "Food"),
even when writing in Khmer.

User question:
{question}

Financial data (already calculated and verified — trust these numbers exactly):
Period: {summary.period}
Currency: {summary.currencyCode}
Total expense this period: {summary.totalExpense}
Previous period expense: {summary.previousPeriodExpense}
Change: {summary.expenseChange}

Category breakdown:
{categories_str}

Example of GOOD Khmer style (for tone reference only, not content):
{{
    "answer": "ចំណាយរបស់អ្នកកើនឡើង ២៨០ ដុល្លារ បើធៀបនឹងខែមុន។ មូលហេតុចម្បងគឺមកពីប្រភេទចំណាយ Food កើនឡើង ២១០ ដុល្លារ និង Transportation កើនឡើង ១២០ ដុល្លារ។",
    "suggestedActions": ["ពិនិត្យមើលចំណាយលើប្រភេទ Food", "កំណត់ថវិកាប្រចាំខែសម្រាប់ Food"]
}}

Return ONLY valid JSON in this exact schema:

{{
    "answer": "",
    "suggestedActions": ["", ""]
}}

Rules:
- answer: 1-3 short sentences, clear, friendly, and natural, referencing the actual numbers/categories above.
- suggestedActions: 1-3 short, practical, specific suggestions based on the data (e.g. mention the specific category that grew).
- Never mention categories or amounts that are not in the data above.
- Never give investment, tax, or legal advice — only spending pattern observations.
- Return ONLY JSON, no markdown, no explanation outside the JSON.
"""

        raw = await self.client.generate(
            prompt,
            model=self.client.text_model,
            temperature=0.3,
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