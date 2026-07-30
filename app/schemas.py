from enum import Enum
from datetime import datetime
from typing import List, Optional, Literal
from uuid import UUID

from pydantic import BaseModel, UUID4, Field, ConfigDict
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ProductBase(BaseModel):
    name: str
    description: str
    price: float


class ProductCreate(ProductBase):
    pass


class Product(ProductBase):
    id: UUID4
    model_config = ConfigDict(from_attributes=True)  # was: class Config: orm_mod=True (typo + v1 syntax)


class ReceiptItem(BaseModel):
    name: Optional[str] = None
    quantity: Optional[str] = None
    price: Optional[str] = None


class ReceiptData(BaseModel):
    merchant: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None
    currency: Optional[str] = None
    subtotal: Optional[str] = None
    tax: Optional[str] = None
    discount: Optional[str] = None
    total: Optional[str] = None
    payment_method: Optional[str] = None
    items: List[ReceiptItem] = []


class ReceiptResponse(BaseModel):
    success: bool
    data: ReceiptData


class TransactionType(str, Enum):
    expense = "expense"
    income = "income"


class TransactionSchema(BaseModel):
    type: TransactionType = Field(default=TransactionType.expense)
    category: str = Field(default="Miscellaneous", min_length=1)
    amount: float = Field(default=0.0, gt=0)


class AllowedCategory(BaseModel):
    id: UUID
    name: str
    categoryType: str  # "EXPENSE" | "INCOME"


class CategoryPredictionRequest(BaseModel):
    transactionType: str
    title: str
    merchantName: str | None = None
    description: str | None = None
    allowedCategories: list[AllowedCategory] = Field(..., min_length=1)


class CategoryPredictionResponse(BaseModel):
    suggestedCategoryId: UUID
    suggestedCategoryName: str
    confidence: float
    reason: str
    modelVersion: str


class CategoryBreakdown(BaseModel):
    name: str
    amount: float


class FinancialSummary(BaseModel):
    period: str
    currencyCode: str
    totalExpense: float
    previousPeriodExpense: float
    expenseChange: float
    categories: list[CategoryBreakdown]


class AssistantQueryRequest(BaseModel):
    question: str
    walletId: str
    dateFrom: datetime
    dateTo: datetime
    financialSummary: FinancialSummary  # <-- the trusted data Spring Boot calculated


class AssistantQueryResponse(BaseModel):
    answer: str
    suggestedActions: list[str]


# Single source of truth for categories — keep this in sync with
# VALID_CATEGORIES in recommendation_service.py / voice_service.py
Category = Literal[
    "Food", "Transport", "Shopping", "Salary", "Bills",
    "Entertainment", "Health", "Education", "Investment", "Gift", "Other",
]

Currency = Literal["USD", "KHR"]
TransactionType = Literal["expense", "income"]
Language = Literal["en", "km"]


# =========================================================
# Shared building blocks
# =========================================================

class TransactionIn(BaseModel):
    type: TransactionType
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


# =========================================================
# /recommendation
# =========================================================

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


