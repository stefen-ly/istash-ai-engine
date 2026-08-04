from datetime import datetime
from pydantic import BaseModel, ConfigDict

from .financial import FinancialSummary


class AssistantQueryRequest(BaseModel):
    question: str
    walletId: str
    dateFrom: datetime
    dateTo: datetime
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
                "answer": "You spent $300 on food this month, which is your highest spending category. Your total expense is $850.50 and your remaining balance is $649.50.",
                "suggestedActions": [
                    "Set a monthly food budget",
                    "Review your restaurant expenses",
                    "Track daily spending"
                ]
            }
        }
    )