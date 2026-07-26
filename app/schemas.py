from pydantic import BaseModel, UUID4,Field
from typing import List, Optional
from enum import Enum
class ProductBase(BaseModel): 
    name: str 
    description: str 
    price: float 

class ProductCreate(ProductBase): 
    pass # means 

class Product(ProductBase):
    id: UUID4
    class Config: 
            orm_mod=True 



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

    category: str = Field(default="Miscellaneous",
        min_length=1
    )

    amount: float = Field(default=0.0,
        gt=0
    )