from typing import Literal

# Single source of truth for categories — keep this in sync with
# VALID_CATEGORIES in recommendation_service.py / voice_service.py
Category = Literal[
    "Food", "Transport", "Shopping", "Salary", "Bills",
    "Entertainment", "Health", "Education", "Investment", "Gift", "Other",
]

Currency = Literal["USD", "KHR"]
TransactionTypeLiteral = Literal["expense", "income"]  # renamed — avoids clashing with the TransactionType Enum in transaction.py
Language = Literal["en", "km"]
