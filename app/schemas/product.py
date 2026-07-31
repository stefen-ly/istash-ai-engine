from pydantic import BaseModel, UUID4, ConfigDict


class ProductBase(BaseModel):
    name: str
    description: str
    price: float


class ProductCreate(ProductBase):
    pass


class Product(ProductBase):
    id: UUID4
    model_config = ConfigDict(from_attributes=True)  # was: class Config: orm_mod=True (typo + v1 syntax)
