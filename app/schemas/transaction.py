from enum import Enum
from uuid import UUID
from pydantic import BaseModel, Field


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
