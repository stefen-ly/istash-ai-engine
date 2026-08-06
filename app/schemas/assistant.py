from datetime import datetime
from pydantic import BaseModel, ConfigDict

from app.schemas.common import Language

from .financial import FinancialSummary


class AssistantQueryRequest(BaseModel):
    question: str
    walletId: str
    dateFrom: datetime
    dateTo: datetime
    lang: Language = "en"
    financialSummary: FinancialSummary

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "How much did I spend on food this month?",
                "walletId": "123e4567-e89b-12d3-a456-426614174000",
                "dateFrom": "2026-08-01T00:00:00",
                "dateTo": "2026-08-31T23:59:59",
                "financialSummary": {
                    "totalIncome": 1500.00,
                    "totalExpense": 850.50,
                    "balance": 649.50,
                    "topCategories": [
                        {
                            "name": "Food",
                            "amount": 300.00
                        },
                        {
                            "name": "Transport",
                            "amount": 120.00
                        }
                    ]
                }
            }
        }
    )


class AssistantQueryResponse(BaseModel):
    answer: str
    suggestedActions: list[str]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "You spent $300 on Food this month, which is your largest category and about 35% of your total $850.50 in expenses. That's up $70.50 compared to last month's $780.",
                "suggestedActions": [
                    "Review your Food spending since it's your top category",
                    "Set a monthly budget for Food",
                    "Compare Food spending again next month to see if the trend continues"
                ]
            }
        }
    )