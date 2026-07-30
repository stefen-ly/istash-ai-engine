import json

from app.services.ollama_client import OllamaClient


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

        category_names = "\n".join(f"- {c.name}" for c in candidates)

        prompt = f"""
You are a financial transaction categorization AI for a Cambodian expense app.

The transaction text (title, merchant, description) may be in:
- Khmer
- English
- Mixed Khmer and English

Read and understand Khmer text directly — do not skip or ignore it.
Category names themselves may also be written in Khmer or English.

Choose exactly ONE category from the allowed list below.

Transaction:
Type: {transaction_type}
Title: {title}
Merchant: {merchant_name or "N/A"}
Description: {description or "N/A"}

Allowed Categories from system:
{category_names}

Category meaning guide (Khmer / English keywords -> category):

Food (អាហារ):
  restaurant, coffee, groceries, meals, drinks,
  ភោជនីយដ្ឋាន, កាហ្វេ,ម្ហូប, បាយ, ភេសជ្ជៈ, ហូបចុក

Transport (ធ្វើដំណើរ):
  taxi, grab, passapp, fuel, gasoline, bus, driving,
  តាក់ស៊ី, ប្រេង, រថយន្ត, ម៉ូតូ, ឡានក្រុង, ធ្វើដំណើរ

Shopping (ទិញឥវ៉ាន់):
  clothes, electronics, online shopping,
  សម្លៀកបំពាក់, ទំនិញ, ទិញឥវ៉ាន់

Bills (វិក្កយបត្រ):
  electricity, water, internet, phone bill, rent, subscription,
  អគ្គិសនី, ទឹក, អ៊ីនធឺណិត, ថ្លៃផ្ទះ, វិក្កយបត្រ

Entertainment (កម្សាន្ត):
  movies, games, music, events,
  ភាពយន្ត, ល្បែង, តន្ត្រី, កម្សាន្ត

Health (សុខភាព):
  doctor, medicine, hospital,
  គ្រូពេទ្យ, ថ្នាំ, មន្ទីរពេទ្យ, សុខភាព

Education (ការអប់រំ):
  school, courses, books,
  សាលារៀន, សៀវភៅ, វគ្គសិក្សា, ការសិក្សា

Return ONLY JSON:

{{
    "category_name": "",
    "confidence": 0.0,
    "reason": ""
}}

Rules:
- category_name MUST exactly match one of the allowed categories listed above
  (match by meaning even if the transaction text is in a different language
  than the category name).
- Never invent a category not in the allowed list.
- reason should be a short sentence, in Khmer if the transaction text was
  mostly Khmer, otherwise English.
- Return ONLY JSON, no markdown, no explanation outside the JSON.
"""

        raw = await self.client.generate(
            prompt,
            model=self.client.text_model,
            temperature=0.1,
        )

        try:
            result = json.loads(self.client.clean_json(raw))
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw}"
            )

        predicted_name = result.get("category_name", "").strip()

        matched = next(
            (c for c in candidates if c.name.lower() == predicted_name.lower()),
            None,
        )

        if matched is None:
            matched = next(
                (c for c in candidates if c.name.lower() in ("other", "ផ្សេងៗ")),
                candidates[0],
            )

        return {
            "suggestedCategoryId": matched.id,
            "suggestedCategoryName": matched.name,
            "confidence": float(result.get("confidence", 0.5)),
            "reason": result.get("reason", "Category predicted by AI."),
            "modelVersion": self.client.text_model,
        }