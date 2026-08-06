from pydantic import BaseModel
from typing import List


class TransactionItem(BaseModel):
    date: str
    title: str
    category: str
    amount: float
    currency: str


class PdfReportRequest(BaseModel):

    user_name: str

    report_title: str

    period: str

    total_income: float

    total_expense: float

    transactions: List[TransactionItem]