from typing import List, Optional
from pydantic import BaseModel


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
    category: Optional[str] = None
    tax: Optional[str] = None
    discount: Optional[str] = None
    total: Optional[str] = None
    payment_method: Optional[str] = None
    items: List[ReceiptItem] = []


class ReceiptResponse(BaseModel):
    success: bool
    data: ReceiptData
