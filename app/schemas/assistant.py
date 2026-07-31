from datetime import datetime
from pydantic import BaseModel

from .financial import FinancialSummary


class AssistantQueryRequest(BaseModel):
    question: str
    walletId: str
    dateFrom: datetime
    dateTo: datetime
    financialSummary: FinancialSummary  # <-- the trusted data Spring Boot calculated


class AssistantQueryResponse(BaseModel):
    answer: str
    suggestedActions: list[str]
