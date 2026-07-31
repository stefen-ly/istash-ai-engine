from pydantic import BaseModel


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
