from datetime import datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field

from .common import Category, Currency, TransactionTypeLiteral, Language


class TransactionIn(BaseModel):
    type: TransactionTypeLiteral
    category: Category
    amount: float = Field(gt=0)
    currency: Currency


class PeriodIn(BaseModel):
    # Spring Boot (Jackson) typically serializes Instant/OffsetDateTime as full
    # ISO-8601 datetimes like "2026-07-30T08:37:47.081Z" — use datetime, not date,
    # or validation fails on the time component.
    model_config = ConfigDict(populate_by_name=True)

    from_: datetime = Field(alias="from")
    to: datetime


class RecommendationRequest(BaseModel):
    user_id: str
    language: Language = "en"
    period: Optional[PeriodIn] = None
    transactions: list[TransactionIn]


class RecommendationSummary(BaseModel):
    total_income_usd: float
    total_expense_usd: float
    category_totals_usd: dict[str, float]


class RecommendationResponse(BaseModel):
    success: bool
    user_id: str
    summary: Optional[RecommendationSummary] = None
    recommendations: Optional[list[str]] = None
    error: Optional[str] = None
    message: Optional[str] = None
